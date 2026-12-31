"""Token-by-token decode for Coil with KV cache and per-token convergence exit.

When a token exits at loop k, its K/V for later loops are filled by copying its last computed K/V
(state-copy, as in MoR/Ouro-style caching), so later tokens can still attend to it at every loop.

Usage:
  python decode.py --run runs_wt/wt_coil --val data/wt_val.txt --eps 0,0.2,0.3,0.4
Prints per eps: NLL (bpc) measured through the incremental path, avg loops, ms/token.
eps=0 means no exit (all Rmax loops) and must match the full-sequence forward (checked).
"""
import argparse, json, math, time
import numpy as np
import torch
import torch.nn.functional as F
from coil.model import LM


def load(run):
    meta = json.load(open(run + ".json"))
    a = meta["args"]
    vocab = 256 if a.get("val_data") else None
    if vocab is None:
        text = open(a["data"]).read(); vocab = len(sorted(set(text)))
    m = LM(vocab, d=a["d"], ctx=a["ctx"], kind=a["kind"], n_layers=a["n_layers"], R=a["R"],
           Rmin=a["Rmin"], Rmax=a["Rmax"], kv_share=bool(a["kv_share"]), damp=bool(a["damp"]),
           modulate=bool(a["modulate"]), inject=a["inject"],
           inject_init=a.get("inject_init", 0.0), inject_decay=a.get("inject_decay", 0.65))
    m.load_state_dict(torch.load(run + ".pt"))
    return m.eval(), a


def block_step(blk, x, cache, k):
    """x: (1,1,D). cache: dict with 'k','v' lists of (1,nh,1,hd). Returns x_out, (k,v) of this step."""
    if blk.n_loops_mod:
        ki = min(k, blk.n_loops_mod - 1); g1, g2 = blk.g1[ki], blk.g2[ki]
    else:
        g1 = g2 = None
    at = blk.attn; D = x.shape[-1]
    q, kk, vv = at.qkv(blk.n1(x, g1)).split(D, dim=-1)
    sh = lambda t: t.view(1, 1, at.nh, at.hd).transpose(1, 2)
    q, kk, vv = sh(q), sh(kk), sh(vv)
    K = torch.cat(cache["k"] + [kk], dim=2); V = torch.cat(cache["v"] + [vv], dim=2)
    y = F.scaled_dot_product_attention(q, K, V)
    x = x + at.o(y.transpose(1, 2).reshape(1, 1, D))
    h = blk.n2(x, g2); u = blk.up(h)
    if blk.n_loops_mod:
        u = u + ((h @ blk.V.t()) * blk.s[ki]) @ blk.U.t()
    return x + blk.down(F.gelu(u)), (kk, vv)


@torch.no_grad()
def run_seq(m, ids, eps, Rmax):
    T = len(ids)
    pre = [{"k": [], "v": []} for _ in m.pre]
    core = [[{"k": [], "v": []} for _ in m.core] for _ in range(Rmax)]
    post = [{"k": [], "v": []} for _ in m.post]
    logits_all, loops = [], []
    for t in range(T):
        h = m.tok(ids[t:t + 1]).view(1, 1, -1) + m.pos.weight[t].view(1, 1, -1)
        for blk, c in zip(m.pre, pre):
            h, kv = block_step(blk, h, c, 0); c["k"].append(kv[0]); c["v"].append(kv[1])
        inj = h; last_kv = None; used = Rmax
        for k in range(Rmax):
            if last_kv is not None and used < Rmax:  # exited: state-copy KV for remaining loops
                for j, c in enumerate(core[k]):
                    c["k"].append(last_kv[j][0]); c["v"].append(last_kv[j][1])
                continue
            ki = min(k, m.Rmax - 1)
            if m.inject == 2:
                x = h + m.ib[ki] * inj
            elif m.inject == 3:
                x = h + m.isched[ki] * inj
            elif m.inject == 4:
                x = h + m.ib[ki] * m.inj_norm(inj)
            else:
                x = h + inj if m.inject else h
            kvs = []
            for blk, c in zip(m.core, core[k]):
                x, kv = block_step(blk, x, c, k); kvs.append(kv)
            for c, kv in zip(core[k], kvs):
                c["k"].append(kv[0]); c["v"].append(kv[1])
            if m.damp:
                x = h + torch.sigmoid(m.a[min(k, m.Rmax - 1)]) * (x - h)
            rel = ((x - h).norm() / (h.norm() + 1e-6)).item()
            h = x; last_kv = kvs
            if eps > 0 and rel < eps and k < Rmax - 1:
                used = k + 1
        loops.append(used)
        for blk, c in zip(m.post, post):
            h, kv = block_step(blk, h, c, 0); c["k"].append(kv[0]); c["v"].append(kv[1])
        logits_all.append(m.head(m.nf(h)).view(-1))
    return torch.stack(logits_all), loops


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--val", required=True)
    p.add_argument("--eps", default="0,0.2,0.3,0.4")
    p.add_argument("--nseq", type=int, default=24)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--out", default="")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    m, args = load(a.run)
    Rmax = args["Rmax"]; ctx = args["ctx"]
    va = np.frombuffer(open(a.val, "rb").read(), dtype=np.uint8).astype(np.int64)
    rng = np.random.default_rng(7)
    starts = rng.integers(0, len(va) - ctx - 1, a.nseq)
    seqs = [torch.from_numpy(va[s:s + ctx + 1].copy()) for s in starts]
    # correctness check: incremental (no exit) == full forward at R=Rmax
    full = m(seqs[0][:-1].view(1, -1), R=Rmax)[0]
    inc, _ = run_seq(m, seqs[0][:-1], 0.0, Rmax)
    err = (full - inc).abs().max().item()
    print(f"check: max |full - incremental| = {err:.2e}")
    out = {"check_max_abs_err": err, "rows": []}
    for eps in [float(e) for e in a.eps.split(",")]:
        nll, n, lp, tt = 0.0, 0, [], 0.0
        for s in seqs:
            t0 = time.perf_counter()
            lg, loops = run_seq(m, s[:-1], eps, Rmax)
            tt += time.perf_counter() - t0
            nll += F.cross_entropy(lg, s[1:], reduction="sum").item(); n += len(loops); lp += loops
        row = dict(eps=eps, bpc=nll / n / math.log(2), avg_loops=float(np.mean(lp)), ms_per_token=tt / n * 1000)
        print(row, flush=True); out["rows"].append(row)
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
