"""Depth ensemble check: does mixing the per-loop predictions of a looped model beat its final readout?

  python depth_mix.py coil_plus2_s0 coil_plus2_s1 coil_s0 --dir runs_arena > results/r10_exit/depth_mix.txt

For R in (trained R, Rmax): final readout vs a uniform mixture of loops lo..R (probabilities: pmix, log-probabilities
renormalized: lmix), and a probability mixture whose loop weights are fitted on 4 other validation batches (rng 999).
Evaluated on train.py's fixed validation set (8 x 64 x ctx bytes, rng 1234). Every mixture needs a readout (coda +
head) after each loop, so it costs extra compute; it only pays if it beats the final readout at the same R.
"""
import argparse, json, math, os
import numpy as np
import torch
import torch.nn.functional as F
from coil.model import LM

p = argparse.ArgumentParser()
p.add_argument("runs", nargs="+")
p.add_argument("--dir", default="runs_arena")
p.add_argument("--val_data", default="data/wt_val.txt")
a = p.parse_args()
torch.set_num_threads(1)
va = np.frombuffer(open(a.val_data, "rb").read(), dtype=np.uint8).astype(np.int64)


def batches(ctx, seed, n):
    rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        ix = rng.integers(0, len(va) - ctx - 1, 64)
        out.append((torch.from_numpy(np.stack([va[i:i + ctx] for i in ix])),
                    torch.from_numpy(np.stack([va[i + 1:i + ctx + 1] for i in ix]))))
    return out


@torch.no_grad()
def per_loop_logprobs(m, x, R):
    h = m.tok(x) + m.pos(torch.arange(x.shape[1]))
    for blk in m.pre:
        h, _ = blk(h)
    inj, out = h, []
    for k in range(R):
        h, _ = m.core_step(h, inj, k, None)
        out.append(F.log_softmax(m.readout(h), -1))
    return torch.stack(out, 0)  # (R, B, T, V)


def bpc(lp, y):
    return F.nll_loss(lp.reshape(-1, lp.size(-1)), y.reshape(-1)).item() / math.log(2)


for name in a.runs:
    j = json.load(open(os.path.join(a.dir, name + ".json"))); g = j["args"]
    m = LM(256, d=g["d"], ctx=g["ctx"], kind=g["kind"], n_layers=g["n_layers"], R=g["R"], Rmin=g["Rmin"],
           Rmax=g["Rmax"], n_pre=g.get("n_pre", 1), n_core=g.get("n_core", 1), n_post=g.get("n_post", 1),
           kv_share=bool(g["kv_share"]), damp=bool(g["damp"]), modulate=bool(g["modulate"]), inject=g["inject"],
           inject_init=g.get("inject_init", 0.0), mlp_act=g.get("mlp_act", "gelu"), lora_rank=g.get("lora_rank", 4),
           coil_lora=bool(g.get("coil_lora", 0)))
    m.load_state_dict(torch.load(os.path.join(a.dir, name + ".pt"), map_location="cpu")); m.eval()
    for R in sorted({g["R"], g["Rmax"]}):
        L = [(per_loop_logprobs(m, x, R), y) for x, y in batches(g["ctx"], 1234, 8)]
        res = {"final": np.mean([bpc(l[-1], y) for l, y in L])}
        for lo in range(1, R - 1):
            ks = list(range(lo, R))
            res[f"pmix{lo + 1}..{R}"] = np.mean([bpc(torch.logsumexp(l[ks], 0) - math.log(len(ks)), y) for l, y in L])
            res[f"lmix{lo + 1}..{R}"] = np.mean([bpc(F.log_softmax(l[ks].mean(0), -1), y) for l, y in L])
        LF = [(per_loop_logprobs(m, x, R), y) for x, y in batches(g["ctx"], 999, 4)]
        w = torch.zeros(R, requires_grad=True); opt = torch.optim.Adam([w], lr=0.1)
        for _ in range(150):
            lw = F.log_softmax(w, 0)[:, None, None, None]
            loss = sum(F.nll_loss(torch.logsumexp(l + lw, 0).reshape(-1, 256), y.reshape(-1)) for l, y in LF) / len(LF)
            opt.zero_grad(); loss.backward(); opt.step()
        lw = F.log_softmax(w.detach(), 0)[:, None, None, None]
        res["pmix_fit"] = np.mean([bpc(torch.logsumexp(l + lw, 0), y) for l, y in L])
        best = min((v, k) for k, v in res.items())
        print(f"{name} R={R} final {res['final']:.4f} best {best[1]} {best[0]:.4f} (gain {res['final'] - best[0]:+.4f}) "
              f"fit weights {[round(v, 3) for v in F.softmax(w.detach(), 0).tolist()]} | "
              + " ".join(f"{k} {v:.4f}" for k, v in res.items()), flush=True)
