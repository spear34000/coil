"""B3 step 2: train the model to read retrieved neighbours (RETRO-style, per byte), instead of only mixing a kNN
distribution into its output after training (kNN-LM, knn_lm.py).

  python retro.py prep  --retriever runs_retro/retrA_dense3                 # index + neighbours, once
  python retro.py train --name retro_coilp_s0 --mode retro --seed 0 [model flags]
  python retro.py train --name base_coilp_s0  --mode none  --seed 0 [model flags]

Leak-free split of the 60 MB training text:
  A = bytes [0, 30M): the memory. A small retriever (dense 3 layers, trained on A only with train.py) turns every
      position of A into a key (its normalized final hidden state), stored in an IVF-PQ index (16 bytes/key).
  B = bytes [30M, 42M): the training text of the model, cut into non-overlapping ctx-byte windows. For every
      position of every window the retriever (run on that window only, like the model) finds the k nearest keys in A.
Validation uses train.py's fixed windows (rng 1234) and knn_lm.py's fit windows (rng 999), searched the same way.

The model sees, at position t, the next m bytes that followed each of the k neighbours in A, as a mixture of the
(shared) byte embeddings weighted by softmax(-dist / T) with a learned per-offset gain and T, plus two confidence
features (log nearest distance, neighbour-weight entropy). It is added to the input embedding; everything after
is the unchanged LM. --mode none trains the same LM on the same windows in the same order without it.

Reported at the end (results/r12_retro/<name>.json): bpc at R=1..6, kNN-LM interpolation with the same neighbours
on top of the model, and for --mode retro two controls: neighbours shuffled across positions, and no neighbours.
"""
import argparse, json, math, os, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import faiss
from coil.model import LM
from coil.retrieval import load_run, features, window_starts, window_hashes, seen_mask

p = argparse.ArgumentParser()
sub = p.add_subparsers(dest="cmd", required=True)
for s in ("prep", "train"):
    q = sub.add_parser(s)
    q.add_argument("--train_data", default="data/wt_train.txt")
    q.add_argument("--val_data", default="data/wt_val.txt")
    q.add_argument("--store", default="data/retro")
    q.add_argument("--threads", type=int, default=4)
pp = sub.choices["prep"]
pp.add_argument("--retriever", default="runs_retro/retrA_dense3")
pp.add_argument("--A_bytes", type=float, default=3e7)
pp.add_argument("--B_lo", type=float, default=3e7)
pp.add_argument("--B_bytes", type=float, default=1.2e7)
pp.add_argument("--k", type=int, default=16)
pp.add_argument("--nprobe", type=int, default=32)
pp.add_argument("--pq_m", type=int, default=16)
pt = sub.choices["train"]
pt.add_argument("--name", required=True)
pt.add_argument("--mode", default="retro", choices=["retro", "none"])
pt.add_argument("--m", type=int, default=4, help="continuation bytes read from each neighbour")
pt.add_argument("--kind", default="coil")
pt.add_argument("--n_layers", type=int, default=6)
pt.add_argument("--n_pre", type=int, default=1)
pt.add_argument("--n_core", type=int, default=1)
pt.add_argument("--n_post", type=int, default=1)
pt.add_argument("--R", type=int, default=4)
pt.add_argument("--Rmin", type=int, default=2)
pt.add_argument("--Rmax", type=int, default=6)
pt.add_argument("--elastic_pR", type=float, default=0.5)
pt.add_argument("--inject", type=int, default=2)
pt.add_argument("--inject_init", type=float, default=0.5)
pt.add_argument("--cr", type=float, default=1.0)
pt.add_argument("--deep_sup", type=float, default=0.3)
pt.add_argument("--coil_lora", type=int, default=1)
pt.add_argument("--lora_rank", type=int, default=2)
pt.add_argument("--d", type=int, default=128)
pt.add_argument("--steps", type=int, default=3000)
pt.add_argument("--bs", type=int, default=32)
pt.add_argument("--lr", type=float, default=2e-3)
pt.add_argument("--muon_lr", type=float, default=0.02)
pt.add_argument("--seed", type=int, default=0)
pt.add_argument("--out", default="runs_retro")
pt.add_argument("--res", default="results/r12_retro")
a = p.parse_args()
torch.set_num_threads(a.threads); faiss.omp_set_num_threads(a.threads)
tr = np.frombuffer(open(a.train_data, "rb").read(), dtype=np.uint8)
va = np.frombuffer(open(a.val_data, "rb").read(), dtype=np.uint8)


def val_starts(ctx, seed, nb):
    """the window starts of train.py's fixed validation set (seed 1234, 8 batches) / knn_lm.py's fit set (999, 4)"""
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.integers(0, len(va) - ctx - 1, 64) for _ in range(nb)])


def windows(src, starts, ctx):
    x = torch.from_numpy(np.stack([src[s:s + ctx] for s in starts]).astype(np.int64))
    y = torch.from_numpy(np.stack([src[s + 1:s + ctx + 1] for s in starts]).astype(np.int64))
    return x, y


# ------------------------------------------------------------------------------------------------------- prep
def prep():
    os.makedirs(a.store, exist_ok=True)
    m, j = load_run(os.path.dirname(a.retriever), os.path.basename(a.retriever))
    ctx, R, d = j["args"]["ctx"], j["args"]["R"], j["args"]["d"]
    nA, B_lo, nwin = int(a.A_bytes), int(a.B_lo), int(a.B_bytes) // ctx
    assert B_lo >= nA, "the training windows must not overlap the memory"
    t0 = time.time()
    nlist = int(2 * math.sqrt(nA))
    starts, lo = window_starts(nA, ctx)
    nsamp = int(np.searchsorted(starts, 40 * nlist)) + 1
    Ks = np.concatenate([features(m, torch.from_numpy(np.stack([tr[s:s + ctx] for s in starts[c:c + 256]])
                                                      .astype(np.int64)), R)[0].numpy()[:, :].reshape(-1, d)
                         for c in range(0, nsamp, 256)]).astype(np.float32)
    idx = faiss.IndexIVFPQ(faiss.IndexFlatL2(d), d, nlist, a.pq_m, 8)
    idx.train(Ks); del Ks
    nk = 0
    for c in range(0, len(starts), 256):
        st, l = starts[c:c + 256], lo[c:c + 256]
        z = features(m, torch.from_numpy(np.stack([tr[s:s + ctx] for s in st]).astype(np.int64)), R)[0].numpy()
        kz = np.concatenate([z[i, l[i]:] for i in range(len(st))]).astype(np.float32)
        idx.add(kz); nk += len(kz)
    assert nk == starts[-1] + ctx, (nk, starts[-1] + ctx)  # key i <-> text position i
    faiss.write_index(idx, os.path.join(a.store, "A.index"))
    print(f"memory: {nk:,} keys from the first {nA:,} bytes, nlist {nlist}, {time.time() - t0:.0f}s", flush=True)
    idx.nprobe = a.nprobe

    def search(src, st):
        z = features(m, windows(src, st, ctx)[0], R)[0].numpy().reshape(-1, d).astype(np.float32)
        D, I = idx.search(z, a.k)
        D[I < 0] = 1e4; I[I < 0] = 0
        return I.reshape(len(st), ctx, a.k).astype(np.int32), D.reshape(len(st), ctx, a.k).astype(np.float16)

    BI = np.lib.format.open_memmap(os.path.join(a.store, "B_I.npy"), "w+", np.int32, (nwin, ctx, a.k))
    BD = np.lib.format.open_memmap(os.path.join(a.store, "B_D.npy"), "w+", np.float16, (nwin, ctx, a.k))
    t1 = time.time()
    for c in range(0, nwin, 256):
        st = B_lo + ctx * np.arange(c, min(c + 256, nwin))
        BI[c:c + len(st)], BD[c:c + len(st)] = search(tr, st)
        if c % 8192 == 0:
            print(f"  B windows {c:,}/{nwin:,}  {time.time() - t1:.0f}s", flush=True)
    BI.flush(); BD.flush()
    ms = 1000 * (time.time() - t1) / (nwin * ctx) * a.threads
    val = {}
    for tag, seed, nb in (("ev", 1234, 8), ("fit", 999, 4)):
        st = val_starts(ctx, seed, nb)
        I, D = search(va, st)
        np.save(os.path.join(a.store, f"{tag}_I.npy"), I); np.save(os.path.join(a.store, f"{tag}_D.npy"), D)
        val[tag] = st.tolist()
    meta = {"retriever": a.retriever, "retriever_params": j["params"], "ctx": ctx, "A_bytes": nA, "keys": nk,
            "B_lo": B_lo, "nwin": nwin, "k": a.k, "nprobe": a.nprobe, "pq_m": a.pq_m, "nlist": nlist,
            "median_d0": float(np.median(BD[:, :, 0].astype(np.float32))), "search_ms_per_query_1thread": ms,
            "time_s": time.time() - t0, "val_starts": val}
    json.dump(meta, open(os.path.join(a.store, "meta.json"), "w"))
    print(f"done: {nwin * ctx:,} training queries at {ms:.2f} ms/query/thread, median nearest dist "
          f"{meta['median_d0']:.3f}, total {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------------------------------------------ model
class RetroEnc(nn.Module):
    """neighbours -> an input feature: sum_i g_i * (p_i @ E) + W [log(d_1 / median), weight entropy], where p_i is the
    softmax(-dist / T) mixture over the k neighbours of the byte i+1 places after each neighbour's key position"""

    def __init__(self, d, m, median_d0):
        super().__init__()
        self.g = nn.Parameter(torch.full((m, d), 0.5)); self.g._no_muon = True
        self.logT = nn.Parameter(torch.tensor(math.log(median_d0)))
        self.f = nn.Linear(2, d, bias=False); self.f.weight._no_muon = True
        nn.init.normal_(self.f.weight, std=0.02)
        self.median = median_d0

    def forward(self, E, cont, D):
        """E (V, d) byte embedding, cont (B, T, k, m) long, D (B, T, k) float"""
        w = torch.softmax(-D / self.logT.exp(), -1)
        B, T, k, m = cont.shape
        P = torch.zeros(B, T, m, E.shape[0]).scatter_add_(3, cont.permute(0, 1, 3, 2),
                                                             w.unsqueeze(2).expand(B, T, m, k).contiguous())
        r = ((P @ E) * self.g).sum(2)
        ent = -(w * (w + 1e-9).log()).sum(-1) / math.log(k)
        return r + self.f(torch.stack([(D[..., 0] / self.median + 1e-6).log(), ent], -1))


def train():
    meta = json.load(open(os.path.join(a.store, "meta.json")))
    ctx, nA, B_lo, nwin = meta["ctx"], meta["A_bytes"], meta["B_lo"], meta["nwin"]
    A = tr[:nA]
    BI = np.load(os.path.join(a.store, "B_I.npy"), mmap_mode="r")
    BD = np.load(os.path.join(a.store, "B_D.npy"), mmap_mode="r")
    offs = np.arange(1, a.m + 1)

    def nb_feats(I, D):
        cont = A[np.minimum(I[..., None].astype(np.int64) + offs, nA - 1)]
        return torch.from_numpy(cont.astype(np.int64)), torch.from_numpy(D.astype(np.float32))

    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    model = LM(256, d=a.d, ctx=ctx, kind=a.kind, n_layers=a.n_layers, R=a.R, n_pre=a.n_pre, n_core=a.n_core,
               n_post=a.n_post, Rmin=a.Rmin, Rmax=a.Rmax, kv_share=False, damp=True, modulate=True,
               inject=a.inject, cr=a.cr, cr_rho=0.5, inject_init=a.inject_init, inject_decay=0.65, mlp_act="gelu",
               mlp_topk=0.0, lora_rank=a.lora_rank, deep_sup=a.deep_sup, coil_lora=bool(a.coil_lora))
    enc = RetroEnc(a.d, a.m, meta["median_d0"]) if a.mode == "retro" else None

    def xadd(cont, D):
        return None if enc is None else enc(model.tok.weight, cont, D)

    from coil.muon import Muon, split_params
    mp, ap = split_params(model)
    ap += list(enc.parameters()) if enc is not None else []
    opts = [Muon(mp, lr=a.muon_lr), torch.optim.AdamW(ap, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.95))]
    for o in opts:
        for g in o.param_groups: g["base_lr"] = g["lr"]
    params = list(model.parameters()) + (list(enc.parameters()) if enc is not None else [])
    n_enc = sum(q.numel() for q in enc.parameters()) if enc is not None else 0
    rng = np.random.default_rng(a.seed)
    log = {"args": vars(a), "store": {k: v for k, v in meta.items() if k != "val_starts"},
           "params": model.n_params(), "params_retro_enc": n_enc, "train": []}
    t0 = time.time()
    for step in range(a.steps):
        lr = a.lr * min(1, (step + 1) / 100) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
        for o in opts:
            for g in o.param_groups: g["lr"] = g["base_lr"] * lr / a.lr
        w = np.sort(rng.integers(0, nwin, a.bs))
        x, y = windows(tr, B_lo + ctx * w, ctx)
        if a.kind == "dense":
            R = None
        else:
            R = a.R if random.random() < a.elastic_pR else random.randint(a.Rmin, a.Rmax)
        loss = model(x, R=R, targets=y, x_add=xadd(*nb_feats(BI[w], BD[w])) if enc is not None else None)
        for o in opts: o.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        for o in opts: o.step()
        if step % 250 == 0 or step == a.steps - 1:
            log["train"].append((step, loss.item(), gn, time.time() - t0))
            extra = f" T/median {enc.logT.exp().item() / meta['median_d0']:.2f} |g| {enc.g.abs().mean().item():.3f}" if enc is not None else ""
            print(f"{a.name} step {step} loss {loss.item():.4f} gn {gn:.2f} t {time.time() - t0:.0f}s{extra}", flush=True)
    train_time = time.time() - t0

    # ---------------------------------------------------------------------------------------------- eval
    model.eval()
    if enc is not None:
        enc.eval()
    V = {}
    for tag in ("ev", "fit"):
        st = np.array(meta["val_starts"][tag])
        x, y = windows(va, st, ctx)
        I = np.load(os.path.join(a.store, f"{tag}_I.npy")); D = np.load(os.path.join(a.store, f"{tag}_D.npy"))
        V[tag] = (x, y, I, D)

    @torch.no_grad()
    def logprobs(tag, R, nb="real"):
        x, y, I, D = V[tag]; out = []
        if nb == "shuffled":  # each position gets the neighbour set of a random other validation position
            perm = np.random.default_rng(0).permutation(I.shape[0] * I.shape[1])
            I = I.reshape(-1, I.shape[-1])[perm].reshape(I.shape); D = D.reshape(-1, D.shape[-1])[perm].reshape(D.shape)
        for c in range(0, len(x), 64):
            xa = xadd(*nb_feats(I[c:c + 64], D[c:c + 64])) if (enc is not None and nb != "none") else None
            lg = model(x[c:c + 64], R=R, x_add=xa)
            out.append(F.log_softmax(lg, -1).reshape(-1, lg.size(-1)))
        return torch.cat(out), y.reshape(-1)

    def bpc(lp, y):
        return F.nll_loss(lp, y, reduction="none") / math.log(2)

    def knn_mix(lp, tag, lam, T):
        _, _, I, D = V[tag]
        w = torch.softmax(-torch.from_numpy(D.reshape(-1, D.shape[-1]).astype(np.float32)) / T, -1)
        nbv = torch.from_numpy(A[np.minimum(I.reshape(-1, I.shape[-1]).astype(np.int64) + 1, nA - 1)].astype(np.int64))
        pk = torch.zeros_like(lp).scatter_add_(1, nbv, w)
        return torch.logsumexp(torch.stack([lp + math.log(1 - lam), (pk + 1e-12).log() + math.log(lam)]), 0)

    seen = seen_mask(np.unique(window_hashes(A)), va, np.array(meta["val_starts"]["ev"]), ctx)
    Rdef = None if a.kind == "dense" else a.R
    lp, y = logprobs("ev", Rdef); pp = bpc(lp, y)
    res = {"bpc": pp.mean().item(), "bpc_novel": pp[~seen].mean().item(), "seen_frac_vs_memory": seen.float().mean().item()}
    if a.kind != "dense":
        res["depth_sweep"] = {R: bpc(*logprobs("ev", R)).mean().item() for R in (1, 2, 3, 4, 6)}
    if enc is not None:
        res["bpc_neighbours_shuffled"] = bpc(*logprobs("ev", Rdef, "shuffled")).mean().item()
        res["bpc_no_neighbours"] = bpc(*logprobs("ev", Rdef, "none")).mean().item()
        res["T_over_median_d0"] = enc.logT.exp().item() / meta["median_d0"]
        res["gain_per_offset"] = enc.g.abs().mean(-1).tolist()
    lpf, yf = logprobs("fit", Rdef); best = None
    for c in (0.1, 0.3, 1.0, 3.0, 10.0):
        for lam in (0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
            b = bpc(knn_mix(lpf, "fit", lam, c * meta["median_d0"]), yf).mean().item()
            if best is None or b < best[0]:
                best = (b, lam, c)
    pk = bpc(knn_mix(lp, "ev", best[1], best[2] * meta["median_d0"]), y)
    res["knn_lm"] = {"bpc": pk.mean().item(), "bpc_novel": pk[~seen].mean().item(), "lam": best[1], "T_over_median_d0": best[2]}
    log.update(res=res, train_time=train_time)
    os.makedirs(a.res, exist_ok=True); os.makedirs(a.out, exist_ok=True)
    json.dump(log, open(os.path.join(a.res, a.name + ".json"), "w"), indent=1)
    torch.save({"model": model.state_dict(), "enc": enc.state_dict() if enc is not None else None},
               os.path.join(a.out, a.name + ".pt"))
    print(f"RESULT {a.name} params {model.n_params()}+{n_enc} bpc {res['bpc']:.4f} (novel {res['bpc_novel']:.4f}) "
          f"+kNN-LM {res['knn_lm']['bpc']:.4f} (lam {best[1]})"
          + (f" | shuffled {res['bpc_neighbours_shuffled']:.4f} none {res['bpc_no_neighbours']:.4f}" if enc is not None else "")
          + f" time {train_time:.0f}s", flush=True)


prep() if a.cmd == "prep" else train()
