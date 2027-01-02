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
pp.add_argument("--resume", type=int, default=0, help="1: reuse the saved index and fill only the training windows still all zero")
pe = sub.add_parser("evalmem")
for q in (pe,):
    q.add_argument("--train_data", default="data/wt_train.txt")
    q.add_argument("--val_data", default="data/wt_val.txt")
    q.add_argument("--store", default="data/retro")
    q.add_argument("--threads", type=int, default=4)
pe.add_argument("runs", nargs="+", help="retro.py train names (results/r12_retro/<name>.json, runs_retro/<name>.pt)")
pe.add_argument("--extra", default="4.2e7:6.0115e7", help="lo:hi bytes of the training text added to the memory at test "
                "time only (default: everything after the training windows)")
pe.add_argument("--dir", default="runs_retro")
pe.add_argument("--res", default="results/r12_retro")
pe.add_argument("--out", default="results/r12_retro/evalmem.json")
pb = sub.add_parser("bench")
pb.add_argument("--train_data", default="data/wt_train.txt")
pb.add_argument("--val_data", default="data/wt_val.txt")
pb.add_argument("--stores", default="data/retro,data/retro_d1")
pb.add_argument("--runs", default="base_coilp_s0,retro_coilp_s0,base_dense6_s0")
pb.add_argument("--dir", default="runs_retro")
pb.add_argument("--res", default="results/r12_retro")
pb.add_argument("--n", type=int, default=64, help="validation windows timed (x 128 queries)")
pb.add_argument("--out", default="results/r12_retro/bench.json")
pb.add_argument("--threads", type=int, default=1)
pb.add_argument("--store", default="data/retro")
pc = sub.add_parser("evalcost")
pc.add_argument("--train_data", default="data/wt_train.txt")
pc.add_argument("--val_data", default="data/wt_val.txt")
pc.add_argument("--store", default="data/retro")
pc.add_argument("--threads", type=int, default=4)
pc.add_argument("runs", nargs="+")
pc.add_argument("--nprobe_list", default="4,8,16,32")
pc.add_argument("--policies", default="stride:1,stride:2,follow:1,follow:2,follow:4,follow:8,follow:16",
                help="stride:s = search every s bytes and advance all pointers; follow:v = advance each pointer only while the memory byte after it matches the actual next byte, search again when fewer than v pointers are left")
pc.add_argument("--index", default="A.index", help="index file in the store (retro.py reindex writes A_<variant>.index)")
pc.add_argument("--hnsw", type=int, default=0, help="M > 0: replace the flat coarse quantizer by an HNSW graph over the same centroids")
pc.add_argument("--ef", type=int, default=64, help="HNSW efSearch")
pc.add_argument("--dir", default="runs_retro")
pc.add_argument("--res", default="results/r12_retro")
pc.add_argument("--out", default="results/r12_retro/evalcost.json")
ps = sub.add_parser("searchbench")
ps.add_argument("--train_data", default="data/wt_train.txt")
ps.add_argument("--val_data", default="data/wt_val.txt")
ps.add_argument("--store", default="data/retro")
ps.add_argument("--threads", type=int, default=1)
ps.add_argument("--indexes", default="A.index,A_pq32x4fs.index")
ps.add_argument("--quantizers", default="flat,hnsw32:16,hnsw32:64")
ps.add_argument("--nprobe_list", default="4,8,16")
ps.add_argument("--n", type=int, default=8192)
ps.add_argument("--out", default="results/r12_retro/searchbench.json")
pr = sub.add_parser("reindex")
pr.add_argument("--train_data", default="data/wt_train.txt")
pr.add_argument("--val_data", default="data/wt_val.txt")
pr.add_argument("--store", default="data/retro")
pr.add_argument("--threads", type=int, default=4)
pr.add_argument("--variants", default="pq32x4fs", help="pq<M>x4fs: IVF-PQ fast-scan, M 4-bit codes per key")
pt = sub.choices["train"]
pt.add_argument("--name", required=True)
pt.add_argument("--mode", default="retro", choices=["retro", "none"])
pt.add_argument("--m", type=int, default=4, help="continuation bytes read from each neighbour")
pt.add_argument("--follow", type=int, default=0, help="train and evaluate with pointer following (RetoMaton): search again only when fewer than this many neighbours are still matching the text (0: search at every byte)")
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
def build_memory(m, R, d, ctx, nA, nlist, starts, lo):
    """IVF-PQ index over the retriever's keys of the first nA bytes (key i <-> text position i), saved to the store"""
    t0 = time.time()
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
    return idx, nk


def prep():
    os.makedirs(a.store, exist_ok=True)
    m, j = load_run(os.path.dirname(a.retriever), os.path.basename(a.retriever))
    ctx, R, d = j["args"]["ctx"], j["args"]["R"], j["args"]["d"]
    nA, B_lo, nwin = int(a.A_bytes), int(a.B_lo), int(a.B_bytes) // ctx
    assert B_lo >= nA, "the training windows must not overlap the memory"
    t0 = time.time()
    nlist = int(2 * math.sqrt(nA))
    starts, lo = window_starts(nA, ctx)
    if a.resume:
        idx = faiss.read_index(os.path.join(a.store, "A.index")); nk = idx.ntotal
        assert nk == starts[-1] + ctx and idx.nlist == nlist, (nk, idx.nlist)
    else:
        idx, nk = build_memory(m, R, d, ctx, nA, nlist, starts, lo)
    idx.nprobe = a.nprobe

    tm = {"feat": 0.0, "search": 0.0, "n": 0}

    def search(src, st):
        t = time.time()
        z = features(m, windows(src, st, ctx)[0], R)[0].numpy().reshape(-1, d).astype(np.float32)
        t2 = time.time()
        D, I = idx.search(z, a.k)
        tm["feat"] += t2 - t; tm["search"] += time.time() - t2; tm["n"] += len(z)
        D[I < 0] = 1e4; I[I < 0] = 0
        return I.reshape(len(st), ctx, a.k).astype(np.int32), D.reshape(len(st), ctx, a.k).astype(np.float16)

    fI, fD = os.path.join(a.store, "B_I.npy"), os.path.join(a.store, "B_D.npy")
    mode = "r+" if a.resume and os.path.exists(fD) else "w+"
    BI = np.lib.format.open_memmap(fI, mode, np.int32, (nwin, ctx, a.k))
    BD = np.lib.format.open_memmap(fD, mode, np.float16, (nwin, ctx, a.k))
    todo = [c for c in range(0, nwin, 256)
            if mode == "w+" or not BD[c:c + 256].reshape(len(BD[c:c + 256]), -1).any(1).all()]
    t1 = time.time()
    for n, c in enumerate(todo):
        st = B_lo + ctx * np.arange(c, min(c + 256, nwin))
        BI[c:c + len(st)], BD[c:c + len(st)] = search(tr, st)
        if n % 32 == 0:
            print(f"  B windows {c:,}/{nwin:,} (chunk {n}/{len(todo)})  {time.time() - t1:.0f}s", flush=True)
    BI.flush(); BD.flush()
    ms = 1000 * (time.time() - t1) / (min(nwin, len(todo) * 256) * ctx) * a.threads
    ms_feat, ms_search = (1000 * tm[k] / max(tm["n"], 1) * a.threads for k in ("feat", "search"))
    val = {}
    for tag, seed, nb in (("ev", 1234, 8), ("fit", 999, 4)):
        st = val_starts(ctx, seed, nb)
        I, D = search(va, st)
        np.save(os.path.join(a.store, f"{tag}_I.npy"), I); np.save(os.path.join(a.store, f"{tag}_D.npy"), D)
        val[tag] = st.tolist()
    meta = {"retriever": a.retriever, "retriever_params": j["params"], "ctx": ctx, "A_bytes": nA, "keys": nk,
            "B_lo": B_lo, "nwin": nwin, "k": a.k, "nprobe": a.nprobe, "pq_m": a.pq_m, "nlist": nlist,
            "median_d0": float(np.median(BD[:, :, 0].astype(np.float32))), "search_ms_per_query_1thread": ms,
            "retriever_ms_per_query_1thread": ms_feat, "faiss_ms_per_query_1thread": ms_search,
            "time_s": time.time() - t0, "resumed": bool(a.resume), "val_starts": val}
    json.dump(meta, open(os.path.join(a.store, "meta.json"), "w"))
    print(f"done: {nwin * ctx:,} training queries at {ms:.2f} ms/query/thread (retriever {ms_feat:.2f}, "
          f"faiss {ms_search:.2f}), median nearest dist "
          f"{meta['median_d0']:.3f}, total {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------------------------------------------ model
class RetroEnc(nn.Module):
    """neighbours -> an input feature: sum_i g_i * (p_i @ E) + W [log(d_1 / median), weight entropy], where p_i is the
    softmax(-dist / T) mixture over the k neighbours of the byte i+1 places after each neighbour's key position"""

    def __init__(self, d, m, median_d0, nfeat=2):
        super().__init__()
        self.g = nn.Parameter(torch.full((m, d), 0.5)); self.g._no_muon = True
        self.logT = nn.Parameter(torch.tensor(math.log(median_d0)))
        self.nfeat = nfeat  # 3: also the fraction of neighbours still alive (pointer following)
        self.f = nn.Linear(nfeat, d, bias=False); self.f.weight._no_muon = True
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
        feats = [(D.min(-1).values / self.median + 1e-6).log(), ent]
        if self.nfeat == 3:
            feats.append((D < 1e3).float().mean(-1))
        return r + self.f(torch.stack(feats, -1))


def make_model(g, median_d0):
    """the LM (+ RetroEnc for --mode retro) from train args g"""
    model = LM(256, d=g.d, ctx=128, kind=g.kind, n_layers=g.n_layers, R=g.R, n_pre=g.n_pre, n_core=g.n_core,
               n_post=g.n_post, Rmin=g.Rmin, Rmax=g.Rmax, kv_share=False, damp=True, modulate=True,
               inject=g.inject, cr=g.cr, cr_rho=0.5, inject_init=g.inject_init, inject_decay=0.65, mlp_act="gelu",
               mlp_topk=0.0, lora_rank=g.lora_rank, deep_sup=g.deep_sup, coil_lora=bool(g.coil_lora))
    fol = getattr(g, "follow", 0)
    return model, (RetroEnc(g.d, g.m, median_d0, 3 if fol else 2) if g.mode == "retro" else None)


def nb_feats(mem, I, D, m):
    """neighbour ids (positions in mem) -> the m bytes after each (clipped to mem), distances as float"""
    cont = mem[np.minimum(I[..., None].astype(np.int64) + np.arange(1, m + 1), len(mem) - 1)]
    return torch.from_numpy(cont.astype(np.int64)), torch.from_numpy(D.astype(np.float32))


@torch.no_grad()
def logprobs(model, enc, x, I, D, R, mem, m, nb="real"):
    """log-probs (N*T, V) over windows x with their neighbours; nb: real | shuffled (each position gets the
    neighbour set of a random other position) | none (no retrieval feature)"""
    if nb == "shuffled":
        perm = np.random.default_rng(0).permutation(I.shape[0] * I.shape[1])
        I = I.reshape(-1, I.shape[-1])[perm].reshape(I.shape); D = D.reshape(-1, D.shape[-1])[perm].reshape(D.shape)
    out = []
    for c in range(0, len(x), 64):
        xa = enc(model.tok.weight, *nb_feats(mem, I[c:c + 64], D[c:c + 64], m)) if (enc is not None and nb != "none") else None
        lg = model(x[c:c + 64], R=R, x_add=xa)
        out.append(F.log_softmax(lg, -1).reshape(-1, lg.size(-1)))
    return torch.cat(out)


def bpc(lp, y):
    return F.nll_loss(lp, y.reshape(-1), reduction="none") / math.log(2)


def knn_mix(lp, I, D, mem, lam, T):
    """kNN-LM: lam * softmax(-dist / T) vote of the neighbours' next bytes + (1 - lam) * model"""
    w = torch.softmax(-torch.from_numpy(D.reshape(-1, D.shape[-1]).astype(np.float32)) / T, -1)
    nbv = torch.from_numpy(mem[np.minimum(I.reshape(-1, I.shape[-1]).astype(np.int64) + 1, len(mem) - 1)].astype(np.int64))
    pk = torch.zeros_like(lp).scatter_add_(1, nbv, w)
    return torch.logsumexp(torch.stack([lp + math.log(1 - lam), (pk + 1e-12).log() + math.log(lam)]), 0)


def knn_eval(lpf, yf, If, Df, lp, y, I, D, mem, median, seen):
    """tune lam, T on the fit windows, report on the eval windows"""
    best = None
    for c in (0.1, 0.3, 1.0, 3.0, 10.0):
        for lam in (0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
            b = bpc(knn_mix(lpf, If, Df, mem, lam, c * median), yf).mean().item()
            if best is None or b < best[0]:
                best = (b, lam, c)
    pk = bpc(knn_mix(lp, I, D, mem, best[1], best[2] * median), y)
    return {"bpc": pk.mean().item(), "bpc_novel": pk[~seen].mean().item(), "lam": best[1], "T_over_median_d0": best[2]}


def train():
    meta = json.load(open(os.path.join(a.store, "meta.json")))
    ctx, nA, B_lo, nwin = meta["ctx"], meta["A_bytes"], meta["B_lo"], meta["nwin"]
    A = tr[:nA]
    BI = np.load(os.path.join(a.store, "B_I.npy"), mmap_mode="r")
    BD = np.load(os.path.join(a.store, "B_D.npy"), mmap_mode="r")
    assert ctx == 128
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    model, enc = make_model(a, meta["median_d0"])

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
        Ib, Db = BI[w], BD[w]
        if a.follow:
            Ib, Db, _ = follow(Ib, Db, x.numpy(), A, a.follow)
        loss = model(x, R=R, targets=y,
                     x_add=enc(model.tok.weight, *nb_feats(A, Ib, Db, a.m)) if enc is not None else None)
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
        V[tag + "_fresh"] = (x, y, I, D)
        if a.follow:
            I, D, frac = follow(I, D, x.numpy(), A, a.follow)
            if tag == "ev":
                searched = frac
        V[tag] = (x, y, I, D)

    def lp_of(tag, R, nb="real"):
        x, y, I, D = V[tag]
        return logprobs(model, enc, x, I, D, R, A, a.m, nb), y

    seen = seen_mask(np.unique(window_hashes(A)), va, np.array(meta["val_starts"]["ev"]), ctx)
    Rdef = None if a.kind == "dense" else a.R
    lp, y = lp_of("ev", Rdef); pp = bpc(lp, y)
    res = {"bpc": pp.mean().item(), "bpc_novel": pp[~seen].mean().item(), "seen_frac_vs_memory": seen.float().mean().item()}
    if a.kind != "dense":
        res["depth_sweep"] = {R: bpc(*lp_of("ev", R)).mean().item() for R in (1, 2, 3, 4, 6)}
    if a.follow:
        res["searched_frac"] = searched
        res["bpc_search_every_byte"] = bpc(*lp_of("ev_fresh", Rdef)).mean().item()
    if enc is not None:
        res["bpc_neighbours_shuffled"] = bpc(*lp_of("ev", Rdef, "shuffled")).mean().item()
        res["bpc_no_neighbours"] = bpc(*lp_of("ev", Rdef, "none")).mean().item()
        res["T_over_median_d0"] = enc.logT.exp().item() / meta["median_d0"]
        res["gain_per_offset"] = enc.g.abs().mean(-1).tolist()
    lpf, yf = lp_of("fit", Rdef)
    res["knn_lm"] = knn_eval(lpf, yf, V["fit"][2], V["fit"][3], lp, y, V["ev"][2], V["ev"][3], A, meta["median_d0"], seen)
    best = (None, res["knn_lm"]["lam"])
    log.update(res=res, train_time=train_time)
    os.makedirs(a.res, exist_ok=True); os.makedirs(a.out, exist_ok=True)
    json.dump(log, open(os.path.join(a.res, a.name + ".json"), "w"), indent=1)
    torch.save({"model": model.state_dict(), "enc": enc.state_dict() if enc is not None else None},
               os.path.join(a.out, a.name + ".pt"))
    print(f"RESULT {a.name} params {model.n_params()}+{n_enc} bpc {res['bpc']:.4f} (novel {res['bpc_novel']:.4f}) "
          f"+kNN-LM {res['knn_lm']['bpc']:.4f} (lam {best[1]})"
          + (f" | shuffled {res['bpc_neighbours_shuffled']:.4f} none {res['bpc_no_neighbours']:.4f}" if enc is not None else "")
          + f" time {train_time:.0f}s", flush=True)



def evalmem():
    """grow the memory at test time only: add the keys of --extra (bytes the model never trained on, after its
    training windows) to the index, search the validation windows again, evaluate every run with both memories"""
    meta = json.load(open(os.path.join(a.store, "meta.json")))
    ctx, nA = meta["ctx"], meta["A_bytes"]
    lo, hi = (int(float(v)) for v in a.extra.split(":"))
    hi = min(hi, len(tr)); assert lo >= meta["B_lo"] + meta["nwin"] * ctx, "the extra memory must not overlap the training windows"
    m, j = load_run(os.path.dirname(meta["retriever"]), os.path.basename(meta["retriever"]))
    R, d = j["args"]["R"], j["args"]["d"]
    f = os.path.join(a.store, f"A+{lo}-{hi}.index")
    t0 = time.time()
    if os.path.exists(f):
        idx = faiss.read_index(f)
    else:
        idx = faiss.read_index(os.path.join(a.store, "A.index"))
        starts, l0 = window_starts(hi - lo, ctx)
        for c in range(0, len(starts), 256):
            st, l = starts[c:c + 256], l0[c:c + 256]
            z = features(m, torch.from_numpy(np.stack([tr[lo + s:lo + s + ctx] for s in st]).astype(np.int64)), R)[0].numpy()
            kz = np.concatenate([z[i, l[i]:] for i in range(len(st))]).astype(np.float32)
            ids = np.concatenate([lo + st[i] + np.arange(l[i], ctx) for i in range(len(st))]).astype(np.int64)
            idx.add_with_ids(kz, ids)
        faiss.write_index(idx, f)
    print(f"memory: {nA:,} + {hi - lo:,} bytes, {idx.ntotal:,} keys ({time.time() - t0:.0f}s)", flush=True)
    idx.nprobe = meta["nprobe"]
    V = {}
    for tag in ("ev", "fit"):
        st = np.array(meta["val_starts"][tag]); x, y = windows(va, st, ctx)
        z = features(m, x, R)[0].numpy().reshape(-1, d).astype(np.float32)
        D, I = idx.search(z, meta["k"]); D[I < 0] = 1e4; I[I < 0] = 0
        V[tag] = {"A": (x, y, np.load(os.path.join(a.store, f"{tag}_I.npy")), np.load(os.path.join(a.store, f"{tag}_D.npy"))),
                  "A+extra": (x, y, I.reshape(len(st), ctx, -1), D.reshape(len(st), ctx, -1).astype(np.float16))}
    frac_extra = float((V["ev"]["A+extra"][2] >= lo).mean())
    seen = seen_mask(np.unique(np.concatenate([window_hashes(tr[:nA]), window_hashes(tr[lo:hi])])), va,
                     np.array(meta["val_starts"]["ev"]), ctx)
    out = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for name in a.runs:
        g = argparse.Namespace(**json.load(open(os.path.join(a.res, name + ".json")))["args"])
        model, enc = make_model(g, meta["median_d0"])
        sd = torch.load(os.path.join(a.dir, name + ".pt"), map_location="cpu")
        model.load_state_dict(sd["model"]); model.eval()
        if enc is not None:
            enc.load_state_dict(sd["enc"]); enc.eval()
        Rdef = None if g.kind == "dense" else g.R
        r = {"extra": [lo, hi], "keys": idx.ntotal, "frac_neighbours_from_extra": frac_extra,
             "seen_frac_vs_memory": seen.float().mean().item()}
        for mem in ("A", "A+extra"):
            x, y, I, D = V["ev"][mem]; xf, yf, If, Df = V["fit"][mem]
            lp = logprobs(model, enc, x, I, D, Rdef, tr, g.m); lpf = logprobs(model, enc, xf, If, Df, Rdef, tr, g.m)
            pp = bpc(lp, y)
            r[mem] = {"bpc": pp.mean().item(), "bpc_novel": pp[~seen].mean().item(),
                      "knn_lm": knn_eval(lpf, yf, If, Df, lp, y, I, D, tr, meta["median_d0"], seen)}
        out[name] = r
        print(f"{name}: memory A {r['A']['bpc']:.4f} (+kNN-LM {r['A']['knn_lm']['bpc']:.4f}) | A+extra "
              f"{r['A+extra']['bpc']:.4f} (+kNN-LM {r['A+extra']['knn_lm']['bpc']:.4f})", flush=True)
        json.dump(out, open(a.out, "w"), indent=1)



def bench():
    """1 thread, same windows: ms per byte for each store's retriever forward and faiss search, and for the models"""
    torch.set_num_threads(1); faiss.omp_set_num_threads(1)
    out = {"threads": 1, "stores": {}, "models": {}}
    st0 = None
    for store in a.stores.split(","):
        meta = json.load(open(os.path.join(store, "meta.json")))
        st0 = np.array(meta["val_starts"]["ev"][:a.n]); x = windows(va, st0, meta["ctx"])[0]
        m, j = load_run(os.path.dirname(meta["retriever"]), os.path.basename(meta["retriever"]))
        idx = faiss.read_index(os.path.join(store, "A.index")); idx.nprobe = meta["nprobe"]
        features(m, x[:8], j["args"]["R"])
        t = time.time(); z = features(m, x, j["args"]["R"])[0].numpy().reshape(-1, j["args"]["d"]).astype(np.float32)
        tf = time.time() - t
        t = time.time(); idx.search(z, meta["k"]); ts = time.time() - t
        out["stores"][store] = {"retriever": meta["retriever"], "retriever_params": j["params"],
                                "retriever_ms_per_byte": 1000 * tf / len(z), "faiss_ms_per_query": 1000 * ts / len(z)}
        print(store, out["stores"][store], flush=True)
        del idx
    meta = json.load(open(os.path.join(a.stores.split(",")[0], "meta.json")))
    x = windows(va, st0, meta["ctx"])[0]; I = np.load(os.path.join(a.stores.split(",")[0], "ev_I.npy"))[:a.n]
    D = np.load(os.path.join(a.stores.split(",")[0], "ev_D.npy"))[:a.n]
    for name in a.runs.split(","):
        g = argparse.Namespace(**json.load(open(os.path.join(a.res, name + ".json")))["args"])
        model, enc = make_model(g, meta["median_d0"])
        sd = torch.load(os.path.join(a.dir, name + ".pt"), map_location="cpu")
        model.load_state_dict(sd["model"]); model.eval()
        if enc is not None:
            enc.load_state_dict(sd["enc"]); enc.eval()
        for R in ([None] if g.kind == "dense" else [1, 4]):
            logprobs(model, enc, x[:8], I[:8], D[:8], R, tr, g.m)
            t = time.time(); logprobs(model, enc, x, I, D, R, tr, g.m); tm = time.time() - t
            out["models"][f"{name} R={R}"] = {"ms_per_byte": 1000 * tm / x.numel()}
            print(name, R, out["models"][f"{name} R={R}"], flush=True)
    json.dump(out, open(a.out, "w"), indent=1)



def searchbench():
    """1-thread search time per query for each index file x coarse quantizer x nprobe, on real eval queries
    (best of 3). Run it on an idle machine."""
    meta = json.load(open(os.path.join(a.store, "meta.json")))
    m, j = load_run(os.path.dirname(meta["retriever"]), os.path.basename(meta["retriever"]))
    st = np.array(meta["val_starts"]["ev"]); x, _ = windows(va, st, meta["ctx"])
    z = features(m, x, j["args"]["R"])[0].numpy().reshape(-1, j["args"]["d"]).astype(np.float32)[:a.n]
    faiss.omp_set_num_threads(1)
    out = {"n_queries": len(z), "k": meta["k"], "rows": []}
    for f in a.indexes.split(","):
        idx = faiss.read_index(os.path.join(a.store, f)); ivf = faiss.extract_index_ivf(idx)
        flat = ivf.quantizer; cent = flat.reconstruct_n(0, ivf.nlist); hqs = {}
        for qn in a.quantizers.split(","):
            if qn == "flat":
                ivf.quantizer = flat
            else:
                M, ef = (int(v) for v in qn[4:].split(":"))
                if M not in hqs:
                    hq = faiss.IndexHNSWFlat(ivf.d, M); hq.hnsw.efConstruction = 200; hq.add(cent); hqs[M] = hq
                hqs[M].hnsw.efSearch = ef; ivf.quantizer = hqs[M]
            ivf.own_fields = False
            for npb in (int(v) for v in a.nprobe_list.split(",")):
                idx.nprobe = npb; ts = []
                for _ in range(3):
                    t = time.time(); idx.search(z, meta["k"]); ts.append(time.time() - t)
                t1 = []  # one query per call, as in decoding
                for _ in range(2):
                    t = time.time()
                    for q in range(min(1024, len(z))):
                        idx.search(z[q:q + 1], meta["k"])
                    t1.append(time.time() - t)
                row = {"index": f, "quantizer": qn, "nprobe": npb, "ms_per_query_1thread": 1000 * min(ts) / len(z),
                       "ms_per_query_1thread_batch1": 1000 * min(t1) / min(1024, len(z))}
                out["rows"].append(row); print(row, flush=True)
        ivf.quantizer = flat
    json.dump(out, open(a.out, "w"), indent=1)


def reindex():
    """rebuild the memory index in other formats from one pass over the memory's keys, keeping the coarse
    centroids of A.index (same inverted lists): IVF-PQ fast-scan (4-bit codes, SIMD list scan)"""
    meta = json.load(open(os.path.join(a.store, "meta.json")))
    ctx, nA = meta["ctx"], meta["A_bytes"]
    m, j = load_run(os.path.dirname(meta["retriever"]), os.path.basename(meta["retriever"]))
    R, d = j["args"]["R"], j["args"]["d"]
    base = faiss.read_index(os.path.join(a.store, "A.index")); ivf = faiss.extract_index_ivf(base)
    nlist = ivf.nlist; cent = ivf.quantizer.reconstruct_n(0, nlist)
    del base, ivf
    # assigning each key with a flat search over all centroids dominated the first version (~7 min per million
    # keys); an HNSW graph over the same centroids assigns keys while adding (add_core with precomputed lists
    # corrupts fast-scan's block-packed lists). The written index gets the flat quantizer back.
    hq = faiss.IndexHNSWFlat(d, 32); hq.hnsw.efConstruction = 200; hq.add(cent); hq.hnsw.efSearch = 64
    starts, lo = window_starts(nA, ctx)
    nsamp = int(np.searchsorted(starts, 40 * nlist)) + 1
    Ks = np.concatenate([features(m, torch.from_numpy(np.stack([tr[s:s + ctx] for s in starts[c:c + 256]])
                                                      .astype(np.int64)), R)[0].numpy().reshape(-1, d)
                         for c in range(0, nsamp, 256)]).astype(np.float32)
    idxs, qs = {}, []
    for v in a.variants.split(","):
        M = int(v[2:v.index("x")]); q = faiss.IndexFlatL2(d); q.add(cent); qs.append(q)
        idx = faiss.IndexIVFPQFastScan(q, d, nlist, M, 4); idx.own_fields = False
        t = time.time(); idx.train(Ks); idx.quantizer = hq; idxs[v] = idx
        print(f"{v}: trained in {time.time() - t:.0f}s", flush=True)
    del Ks
    t0 = time.time(); buf = []; nk = 0
    for c in range(0, len(starts), 256):
        st, l = starts[c:c + 256], lo[c:c + 256]
        z = features(m, torch.from_numpy(np.stack([tr[s:s + ctx] for s in st]).astype(np.int64)), R)[0].numpy()
        buf.append(np.concatenate([z[i, l[i]:] for i in range(len(st))]).astype(np.float32))
        if sum(len(b) for b in buf) >= 1_000_000 or c + 256 >= len(starts):
            kz = np.concatenate(buf); buf = []
            for idx in idxs.values():
                idx.add(kz)
            nk += len(kz)
            if (nk // 1_000_000) % 5 == 0:
                print(f"  {nk:,} keys  {time.time() - t0:.0f}s", flush=True)
    assert nk == starts[-1] + ctx, nk
    for (v, idx), q in zip(idxs.items(), qs):
        idx.quantizer = q
        faiss.write_index(idx, os.path.join(a.store, f"A_{v}.index"))
    print(f"done: {nk:,} keys into {list(idxs)} in {time.time() - t0:.0f}s", flush=True)


def sparse(I, D, s):
    """search only at every s-th position of a window; in between, follow the pointers: position t reuses the
    neighbours found at b = t - t % s, each advanced by t - b bytes in the memory text (RetoMaton-style)"""
    T = I.shape[1]; b = (np.arange(T) // s) * s
    return I[:, b, :] + (np.arange(T) - b)[None, :, None].astype(I.dtype), D[:, b, :]


def follow(I, D, x, mem, v):
    """RetoMaton-style pointer following over windows: I, D (N, T, k) are the neighbours a search would return at
    each position, x (N, T) the input bytes. A pointer p held at position t-1 survives to t (as p + 1) only if the
    memory byte after it equals the actual next byte x[:, t]; dead pointers get distance 1e4 (weight ~0). A new search
    is made when fewer than v pointers are alive. Returns the neighbours used and the fraction of positions searched."""
    N, T, k = I.shape
    Io = np.empty((N, T, k), np.int64); Do = np.empty((N, T, k), np.float32)
    cur_I = I[:, 0].astype(np.int64).copy(); cur_D = D[:, 0].astype(np.float32).copy()
    alive = np.ones((N, k), bool); n_search = N
    Io[:, 0], Do[:, 0] = cur_I, cur_D
    for t in range(1, T):
        alive &= mem[np.minimum(cur_I + 1, len(mem) - 1)] == x[:, t][:, None]
        cur_I = cur_I + 1
        need = alive.sum(1) < v
        cur_I[need] = I[need, t]; cur_D[need] = D[need, t]; alive[need] = True; n_search += int(need.sum())
        Io[:, t] = cur_I; Do[:, t] = np.where(alive, cur_D, 1e4)
    return Io, Do.astype(np.float16), n_search / (N * T)


def evalcost():
    """search cost vs quality at test time, no retraining: nprobe (IVF lists scanned per search) x stride (search
    every s bytes, follow pointers in between). faiss time is measured on 1 thread."""
    meta = json.load(open(os.path.join(a.store, "meta.json")))
    ctx = meta["ctx"]
    m, j = load_run(os.path.dirname(meta["retriever"]), os.path.basename(meta["retriever"]))
    R, d = j["args"]["R"], j["args"]["d"]
    idx = faiss.read_index(os.path.join(a.store, a.index))
    if a.hnsw:
        ivf = faiss.extract_index_ivf(idx)
        hq = faiss.IndexHNSWFlat(ivf.d, a.hnsw); hq.hnsw.efConstruction = 200
        hq.add(ivf.quantizer.reconstruct_n(0, ivf.nlist)); hq.hnsw.efSearch = a.ef
        ivf.quantizer = hq; ivf.own_fields = False; keep = hq  # noqa: F841 (the index does not own it)
    Z, XY = {}, {}
    for tag in ("ev", "fit"):
        st = np.array(meta["val_starts"][tag]); XY[tag] = windows(va, st, ctx)
        Z[tag] = features(m, XY[tag][0], R)[0].numpy().reshape(-1, d).astype(np.float32)
    seen = seen_mask(np.unique(window_hashes(tr[:meta["A_bytes"]])), va, np.array(meta["val_starts"]["ev"]), ctx)
    models = {}
    for name in a.runs:
        g = argparse.Namespace(**json.load(open(os.path.join(a.res, name + ".json")))["args"])
        model, enc = make_model(g, meta["median_d0"])
        sd = torch.load(os.path.join(a.dir, name + ".pt"), map_location="cpu")
        model.load_state_dict(sd["model"]); model.eval()
        if enc is not None:
            enc.load_state_dict(sd["enc"]); enc.eval()
        models[name] = (model, enc, g)
    base_lp = {}  # a model without retrieval: log-probs do not depend on the neighbours
    out = {"store": a.store, "index": a.index, "hnsw": a.hnsw, "ef": a.ef, "grid": {}}
    for npb in (int(v) for v in a.nprobe_list.split(",")):
        idx.nprobe = npb
        faiss.omp_set_num_threads(1)
        t = time.time(); idx.search(Z["ev"][:8192], meta["k"]); ms = 1000 * (time.time() - t) / 8192
        faiss.omp_set_num_threads(a.threads)
        NB = {}
        for tag in ("ev", "fit"):
            D, I = idx.search(Z[tag], meta["k"]); D[I < 0] = 1e4; I[I < 0] = 0
            NB[tag] = (I.reshape(-1, ctx, meta["k"]).astype(np.int64), D.reshape(-1, ctx, meta["k"]).astype(np.float16))
        for pol in a.policies.split(","):
            kind, v = pol.split(":"); v = int(v)
            if kind == "stride":
                (Ie, De), (If, Df) = sparse(*NB["ev"], v), sparse(*NB["fit"], v); frac = 1 / v
            else:
                Ie, De, frac = follow(*NB["ev"], XY["ev"][0].numpy(), tr, v)
                If, Df, _ = follow(*NB["fit"], XY["fit"][0].numpy(), tr, v)
            row = {"faiss_ms_per_search_1thread": ms, "searched_frac": frac, "faiss_ms_per_byte_1thread": ms * frac}
            for name, (model, enc, g) in models.items():
                Rdef = None if g.kind == "dense" else g.R
                (x, y), (xf, yf) = XY["ev"], XY["fit"]
                if enc is None and name in base_lp:
                    lp, lpf = base_lp[name]
                else:
                    lp = logprobs(model, enc, x, Ie, De, Rdef, tr, g.m); lpf = logprobs(model, enc, xf, If, Df, Rdef, tr, g.m)
                    if enc is None:
                        base_lp[name] = (lp, lpf)
                pp = bpc(lp, y)
                row[name] = {"bpc": pp.mean().item(), "bpc_novel": pp[~seen].mean().item(),
                             "knn_lm": knn_eval(lpf, yf, If, Df, lp, y, Ie, De, tr, meta["median_d0"], seen)}
            out["grid"][f"nprobe{npb}_{pol}"] = row
            print(f"nprobe {npb:>3} {pol:<9} searched {frac:.3f} ({ms * frac:.3f} ms/byte): " + " | ".join(
                f"{n} {r['bpc']:.4f} knn {r['knn_lm']['bpc']:.4f}" for n, r in row.items() if isinstance(r, dict)), flush=True)
            json.dump(out, open(a.out, "w"), indent=1)


{"prep": prep, "train": train, "evalmem": evalmem, "bench": bench, "evalcost": evalcost, "reindex": reindex, "searchbench": searchbench}[a.cmd]()
