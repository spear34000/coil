"""B3 (hippocampal episodic memory): kNN-LM on top of a trained CPU run, no training.

  python knn_lm.py coil_plus2_s0 dense3_s0 dense6_s0 --dir runs_arena --store 1e6,3e6,1e7 --out results/r11_knn/knn.json

Datastore: run the model over the first N bytes of the training text (windows of ctx, stride ctx/2; each position is
kept once, with at least ctx/2 bytes of context except in the first window). Key = the normalized final hidden state
fed to the LM head, value = the next byte. At test time the same key is computed for each validation position, the k
nearest stored keys (squared L2, faiss IVF with fp16 storage) vote for their next bytes with weights softmax(-dist / T), and
  p = lam * p_knn + (1 - lam) * p_model        (Khandelwal et al. 2020, "Generalization through Memorization")
lam and T are chosen on 4 separate validation batches (rng 999); bpc is reported on train.py's fixed validation set
(8 x 64 x ctx bytes, rng 1234). Train (wt_train.txt) and validation (wt_val.txt) are different WikiText articles,
but Wikipedia repeats sentences across articles, so bpc is also reported on the "novel" positions: those whose 32-byte
window ending at the target does not occur anywhere in the 60 MB training text.
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F
import faiss
from coil.model import LM

p = argparse.ArgumentParser()
p.add_argument("runs", nargs="+")
p.add_argument("--dir", default="runs_arena")
p.add_argument("--train_data", default="data/wt_train.txt")
p.add_argument("--val_data", default="data/wt_val.txt")
p.add_argument("--store", default="1e6,3e6,1e7", help="datastore sizes in bytes of training text (prefixes of the largest)")
p.add_argument("--k", type=int, default=32)
p.add_argument("--nprobe", type=int, default=32)
p.add_argument("--threads", type=int, default=4)
p.add_argument("--index", default="ivf_fp16", choices=["ivf_fp16", "ivfpq"],
               help="ivf_fp16: exact-ish keys, one index per store size; ivfpq: product-quantized keys (pq_m bytes "
                    "each) added in a stream, evaluated as the store grows (fits the whole training text in RAM)")
p.add_argument("--pq_m", type=int, default=16)
p.add_argument("--out", default="results/r11_knn/knn.json")
a = p.parse_args()
torch.set_num_threads(a.threads); faiss.omp_set_num_threads(a.threads)
sizes = sorted(int(float(s)) for s in a.store.split(","))
tr = np.frombuffer(open(a.train_data, "rb").read(), dtype=np.uint8).astype(np.int64)
va = np.frombuffer(open(a.val_data, "rb").read(), dtype=np.uint8).astype(np.int64)


def load(name):
    j = json.load(open(os.path.join(a.dir, name + ".json"))); g = j["args"]
    m = LM(256, d=g["d"], ctx=g["ctx"], kind=g["kind"], n_layers=g["n_layers"], R=g["R"], Rmin=g["Rmin"],
           Rmax=g["Rmax"], n_pre=g.get("n_pre", 1), n_core=g.get("n_core", 1), n_post=g.get("n_post", 1),
           kv_share=bool(g["kv_share"]), damp=bool(g["damp"]), modulate=bool(g["modulate"]), inject=g["inject"],
           inject_init=g.get("inject_init", 0.0), mlp_act=g.get("mlp_act", "gelu"), lora_rank=g.get("lora_rank", 4),
           coil_lora=bool(g.get("coil_lora", 0)))
    m.load_state_dict(torch.load(os.path.join(a.dir, name + ".pt"), map_location="cpu")); m.eval()
    return m, j


@torch.no_grad()
def features(m, x, R):
    """(normalized hidden state fed to the head, log-probs) at every position, trained depth, no exit"""
    h = m.tok(x) + m.pos(torch.arange(x.shape[1]))
    if m.kind == "dense":
        for blk in m.layers:
            h, _ = blk(h)
    else:
        for blk in m.pre:
            h, _ = blk(h)
        inj = h
        for k in range(R):
            h, _ = m.core_step(h, inj, k, None)
        for blk in m.post:
            h, _ = blk(h)
    z = m.nf(h)
    return z, F.log_softmax(m.head(z), -1)


def batches(ctx, seed, n):
    rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        ix = rng.integers(0, len(va) - ctx - 1, 64)
        out.append((torch.from_numpy(np.stack([va[i:i + ctx] for i in ix])),
                    torch.from_numpy(np.stack([va[i + 1:i + ctx + 1] for i in ix]))))
    return out


def build_store(m, R, ctx, n):
    """keys (fp16) and next-byte values (uint8), one per position, in text order"""
    half = ctx // 2
    starts = np.arange(0, n - ctx - 1, half)
    lo = np.where(starts == 0, 0, half)  # the first window keeps every position
    K = np.empty((int((ctx - lo).sum()), m.tok.weight.shape[1]), np.float16)
    V = np.empty(len(K), np.uint8)
    pos = 0
    for c in range(0, len(starts), 256):
        st, l = starts[c:c + 256], lo[c:c + 256]
        x = torch.from_numpy(np.stack([tr[s:s + ctx] for s in st]))
        y = np.stack([tr[s + 1:s + ctx + 1] for s in st])
        z = features(m, x, R)[0].numpy()
        for i in range(len(st)):
            k = ctx - l[i]
            K[pos:pos + k] = z[i, l[i]:]; V[pos:pos + k] = y[i, l[i]:]; pos += k
    return K, V


def mix_bpc(lp, D, I, vals, y, lam, T, per_pos=False):
    """lp (N,V) model log-probs, D/I (N,k) neighbours, y (N,) targets -> bpc of the interpolation"""
    w = torch.softmax(-torch.from_numpy(D) / T, -1)
    nb = torch.from_numpy(vals[I].astype(np.int64))
    pk = torch.zeros_like(lp).scatter_add_(1, nb, w)
    pm = torch.logsumexp(torch.stack([lp + math.log(1 - lam), (pk + 1e-12).log() + math.log(lam)]), 0)
    if per_pos:
        return F.nll_loss(pm, y, reduction="none") / math.log(2)
    return F.nll_loss(pm, y).item() / math.log(2)


def seen_mask(ctx, seed, nb, L):
    """True where the L bytes ending at the target byte (L-1 bytes of context + target) occur anywhere in the whole
    training text: those positions can be recalled verbatim, the rest need generalization"""
    P = np.uint64(1099511628211)
    def hashes(b):
        b = b.astype(np.uint64); h = np.zeros(len(b) - L + 1, np.uint64)
        with np.errstate(over="ignore"):
            for j in range(L):
                h = h * P + b[j:len(b) - L + 1 + j]
        return h
    train_h = np.unique(hashes(tr))
    rng = np.random.default_rng(seed); masks = []
    for _ in range(nb):
        ix = rng.integers(0, len(va) - ctx - 1, 64)
        for i in ix:  # window k of va[i+2-L : i+ctx+1] ends at target index i+1+k
            if i + 2 - L < 0:
                masks.append(np.zeros(ctx, bool)); continue
            vh = hashes(va[i + 2 - L:i + ctx + 1])
            j = np.searchsorted(train_h, vh).clip(max=len(train_h) - 1)
            masks.append(train_h[j] == vh)
    return torch.from_numpy(np.concatenate(masks))


SEEN = seen_mask(128, 1234, 8, 32)
print(f"validation positions whose 32-byte window occurs verbatim in the training text: {SEEN.float().mean().item():.2%}", flush=True)

def evaluate(idx, Vn, nk, n, Q, r, extra):
    """search the validation queries, tune lam/T on the fit batches, report bpc (all / novel positions) and a
    surprise-gated variant that only searches where the model's own predictive entropy is high"""
    (Zf, Lf, Yf), (Ze, Le, Ye, He, nll_m) = Q
    idx.nprobe = a.nprobe
    Df, If = idx.search(Zf, a.k)
    t = time.time(); De, Ie = idx.search(Ze, a.k); ms_q = 1000 * (time.time() - t) / len(Ze) * a.threads
    scale = float(np.median(Df[:, 0])) + 1e-6
    best = None
    for c in (0.1, 0.3, 1.0, 3.0, 10.0):
        for lam in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
            b = mix_bpc(Lf, Df, If, Vn, Yf, lam, c * scale)
            if best is None or b < best[0]:
                best = (b, lam, c)
    pp = mix_bpc(Le, De, Ie, Vn, Ye, best[1], best[2] * scale, per_pos=True); bpc = pp.mean().item()
    novel_knn = pp[~SEEN].mean().item()
    gate = {}
    for q in (0.25, 0.5, 0.75):
        on = He > torch.quantile(He, q)
        gate[f"search_{1 - q:.2f}"] = torch.where(on, pp, nll_m).mean().item()
    d = {"keys": nk, "bpc_knn": bpc, "gain": r["bpc_model"] - bpc, "lam": best[1], "T_over_median_d": best[2],
         "bpc_knn_novel": novel_knn, "gain_novel": r["bpc_model_novel"] - novel_knn,
         "ms_per_query_1thread": ms_q, "surprise_gated_bpc": gate, **extra}
    r["stores"][str(n)] = d
    print(f"   store {n:>11,} bytes ({nk:,} keys): bpc {bpc:.4f} (gain {r['bpc_model'] - bpc:+.4f}, "
          f"novel positions {novel_knn:.4f} vs {r['bpc_model_novel']:.4f}) lam {best[1]} T {best[2]}x  "
          f"search {ms_q:.2f} ms/query/thread | searching only the most uncertain 75/50/25% of tokens: "
          + " / ".join(f"{v:.4f}" for v in gate.values()), flush=True)


out = json.load(open(a.out)) if os.path.exists(a.out) else {}
for name in a.runs:
    m, j = load(name); g = j["args"]; R = g["R"]; ctx = g["ctx"]

    def queries(seed, nb):
        Z, L, Y = [], [], []
        for x, y in batches(ctx, seed, nb):
            z, lp = features(m, x, R)
            Z.append(z.reshape(-1, z.size(-1))); L.append(lp.reshape(-1, lp.size(-1))); Y.append(y.reshape(-1))
        return torch.cat(Z).numpy().astype(np.float32), torch.cat(L), torch.cat(Y)

    Zf, Lf, Yf = queries(999, 4)
    Ze, Le, Ye = queries(1234, 8)
    He = -(Le.exp() * Le).sum(-1)
    nll_m = F.nll_loss(Le, Ye, reduction="none") / math.log(2)
    Q = ((Zf, Lf, Yf), (Ze, Le, Ye, He, nll_m))
    r = {"params": j["params"], "bpc_model": nll_m.mean().item(), "bpc_model_novel": nll_m[~SEEN].mean().item(),
         "seen_frac": SEEN.float().mean().item(), "index": a.index, "stores": {}}
    print(f"{name}: model bpc {r['bpc_model']:.4f} ({a.index})", flush=True)
    t0 = time.time()
    if a.index == "ivf_fp16":
        K, V = build_store(m, R, ctx, sizes[-1])
        r["build_s"] = time.time() - t0
        for n in sizes:
            nk = min(len(K), n)  # one key per byte, in text order: the first nk keys come from the first ~n bytes
            Kn, Vn = K[:nk], V[:nk]
            nlist = int(2 * math.sqrt(nk))
            q = faiss.IndexFlatL2(Kn.shape[1])
            idx = faiss.IndexIVFScalarQuantizer(q, Kn.shape[1], nlist, faiss.ScalarQuantizer.QT_fp16)
            sample = Kn[np.sort(np.random.default_rng(0).choice(nk, min(nk, 40 * nlist), replace=False))]
            idx.train(sample.astype(np.float32))
            for c in range(0, nk, 1_000_000):
                idx.add(Kn[c:c + 1_000_000].astype(np.float32))
            evaluate(idx, Vn, nk, n, Q, r, {"nlist": nlist, "bytes_per_key": 2 * Kn.shape[1]})
            del idx
    else:
        nmax = min(sizes[-1], len(tr))
        nlist = int(2 * math.sqrt(nmax))
        Ks, _ = build_store(m, R, ctx, min(nmax, 40 * nlist + ctx))  # training sample: keys of the first bytes
        d = Ks.shape[1]
        q = faiss.IndexFlatL2(d); idx = faiss.IndexIVFPQ(q, d, nlist, a.pq_m, 8)
        idx.train(Ks.astype(np.float32)); del Ks
        half = ctx // 2
        starts = np.arange(0, nmax - ctx - 1, half)
        V = np.empty(nmax, np.uint8); nk = 0; todo = list(sizes)
        for c in range(0, len(starts), 256):
            st = starts[c:c + 256]
            x = torch.from_numpy(np.stack([tr[s:s + ctx] for s in st]))
            y = np.stack([tr[s + 1:s + ctx + 1] for s in st])
            z = features(m, x, R)[0].numpy()
            lo = np.where(st == 0, 0, half)
            kz = np.concatenate([z[i, lo[i]:] for i in range(len(st))]).astype(np.float32)
            V[nk:nk + len(kz)] = np.concatenate([y[i, lo[i]:] for i in range(len(st))]); idx.add(kz); nk += len(kz)
            last = c + 256 >= len(starts)
            while todo and (nk >= todo[0] - ctx or last):
                n = todo.pop(0)
                evaluate(idx, V[:nk], nk, n, Q, r, {"nlist": nlist, "bytes_per_key": a.pq_m,
                                                     "elapsed_s": time.time() - t0})
    out[name] = r
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
