"""B2: compare early-exit criteria on saved CPU runs (eval only, no training).

  python exit_sweep.py coil_plus2_s0 coil_s0 ... --dir runs_arena --out results/r10_exit/exit_sweep.json

Criteria (a token stops looping once its criterion fires; stopped tokens keep their state, as in LM.forward):
  rel      relative hidden-state change |h_k - h_{k-1}| / |h_{k-1}| < thr   (the current Coil exit; free)
  ent      entropy (nats) of the full readout (coda + head) after loop k < thr   (costs one coda pass per loop)
  ent_head entropy of head(norm(h_k)), skipping the coda < thr                     (costs one head matmul per loop)
  kl       KL(p_{k-1} || p_k) between consecutive full readouts < thr             (costs one coda pass per loop)
Oracle (upper bound, ignores that exited tokens change later tokens' context): per token, the earliest loop whose
readout CE is within 0 of the full-depth CE, and the per-token best-loop bpc.

Cost is reported as avg loops and as block passes per token:
  pre + loops * core + (readouts for the criterion) * coda + final coda (+ head matmuls as a fraction of a block).
Uses the same fixed validation set as train.py (8 x 64 x ctx bytes, rng 1234).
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
p.add_argument("--out", default="results/r10_exit/exit_sweep.json")
p.add_argument("--threads", type=int, default=1)
a = p.parse_args()
torch.set_num_threads(a.threads)

THR = {"rel": [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0],
       "ent": [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0],
       "ent_head": [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0],
       "kl": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]}
va = np.frombuffer(open(a.val_data, "rb").read(), dtype=np.uint8).astype(np.int64)


def load(name):
    j = json.load(open(os.path.join(a.dir, name + ".json"))); g = j["args"]
    kw = dict(d=g["d"], ctx=g["ctx"], kind=g["kind"], n_layers=g["n_layers"], R=g["R"],
              n_pre=g.get("n_pre", 1), n_core=g.get("n_core", 1), n_post=g.get("n_post", 1), Rmin=g["Rmin"],
              Rmax=g["Rmax"], kv_share=bool(g["kv_share"]), damp=bool(g["damp"]), modulate=bool(g["modulate"]),
              inject=g["inject"], inject_init=g.get("inject_init", 0.0), mlp_act=g.get("mlp_act", "gelu"),
              lora_rank=g.get("lora_rank", 4), coil_lora=bool(g.get("coil_lora", 0)))
    m = LM(256, **kw); m.load_state_dict(torch.load(os.path.join(a.dir, name + ".pt"), map_location="cpu")); m.eval()
    return m, j


def ent_of(lg):
    lp = F.log_softmax(lg, -1)
    return -(lp.exp() * lp).sum(-1), lp


@torch.no_grad()
def run(m, x, y, R, crit=None, thr=None, per_loop=False):
    B, T = x.shape
    h = m.tok(x) + m.pos(torch.arange(T))
    for blk in m.pre:
        h, _ = blk(h)
    inj = h
    active = torch.ones(B, T, 1, dtype=torch.bool)
    loops = torch.zeros(B, T); reads = torch.zeros(B, T); heads = torch.zeros(B, T)
    prev_lp, ces = None, []
    for k in range(R):
        h_new, _ = m.core_step(h, inj, k, None)
        h_new = torch.where(active, h_new, h)
        act = active.squeeze(-1)
        loops += act.float()
        stop = torch.zeros(B, T, dtype=torch.bool)
        if crit == "rel":
            stop = (h_new - h).norm(dim=-1) / (h.norm(dim=-1) + 1e-6) < thr
        elif crit in ("ent", "kl") or per_loop:
            lg = m.readout(h_new)
            if per_loop:
                ces.append(F.cross_entropy(lg.view(-1, lg.size(-1)), y.view(-1), reduction="none").view(B, T))
            if crit is not None:
                reads += act.float()
                e, lp = ent_of(lg)
                if crit == "ent":
                    stop = e < thr
                elif prev_lp is not None:
                    stop = (prev_lp.exp() * (prev_lp - lp)).sum(-1) < thr
                prev_lp = lp
        elif crit == "ent_head":
            heads += act.float()
            stop = ent_of(m.head(m.nf(h_new)))[0] < thr
        if k < R - 1:
            active = active & ~stop.unsqueeze(-1)
        h = h_new
    lg = m.readout(h)
    ce = F.cross_entropy(lg.view(-1, lg.size(-1)), y.view(-1))
    return ce.item(), loops.mean().item(), reads.mean().item(), heads.mean().item(), ces


out = json.load(open(a.out)) if os.path.exists(a.out) else {}
for name in a.runs:
    m, j = load(name); g = j["args"]
    erng = np.random.default_rng(1234)
    EV = []
    for _ in range(8):
        ix = erng.integers(0, len(va) - g["ctx"] - 1, 64)
        EV.append((torch.from_numpy(np.stack([va[i:i + g["ctx"]] for i in ix])),
                   torch.from_numpy(np.stack([va[i + 1:i + g["ctx"] + 1] for i in ix]))))
    n_pre, n_core, n_post = len(m.pre), len(m.core), len(m.post)
    head_frac = 256 * g["d"] / (12 * g["d"] ** 2)  # head matmul vs one block's matmuls (attention scores ignored)

    def agg(crit=None, thr=None, R=None):
        R = R or g["Rmax"]
        s = np.zeros(4)
        for x, y in EV:
            s += np.array(run(m, x, y, R, crit, thr)[:4])
        ce, lo, rd, hd = s / len(EV)
        passes = n_pre + lo * n_core + rd * n_post + n_post + (rd + hd + 1) * head_frac
        return {"bpc": ce / math.log(2), "avg_loops": lo, "block_passes": passes}

    r = {"params": j["params"], "trained_R": g["R"], "Rmax": g["Rmax"], "ref": agg(R=g["R"]), "full": agg()}
    # oracle from per-loop readouts at full depth
    ces = []
    for x, y in EV:
        ces.append(torch.stack(run(m, x, y, g["Rmax"], per_loop=True)[4], -1))  # (B,T,R)
    C = torch.cat(ces, 0)
    first_ok = (C <= C[..., -1:] + 1e-9).float().argmax(-1) + 1
    r["oracle"] = {"per_loop_bpc": (C.mean((0, 1)) / math.log(2)).tolist(),
                   "best_loop_bpc": (C.min(-1).values.mean() / math.log(2)).item(),
                   "loops_to_match_full": first_ok.float().mean().item()}
    for crit, ths in THR.items():
        r[crit] = {str(t): agg(crit, t) for t in ths}
    out[name] = r
    tol = r["ref"]["bpc"] + 0.005
    best = {c: min([v for v in r[c].values() if v["bpc"] <= tol], key=lambda v: v["block_passes"], default=None)
            for c in THR}
    print(f'{name}: ref R={g["R"]} bpc {r["ref"]["bpc"]:.4f} passes {r["ref"]["block_passes"]:.2f} | oracle loops '
          f'{r["oracle"]["loops_to_match_full"]:.2f} best-loop bpc {r["oracle"]["best_loop_bpc"]:.4f}', flush=True)
    for c, v in best.items():
        print(f'   {c:9s} ' + (f'bpc {v["bpc"]:.4f} loops {v["avg_loops"]:.2f} passes {v["block_passes"]:.2f}'
                               if v else 'never within 0.005 of ref'), flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
