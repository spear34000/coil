"""H4: retrieved neighbours x adaptive depth (eval only, no training).

  python retro_exit.py retro_coilp_s0 retro_coilp_s1 base_coilp_s0 base_coilp_s1 retro_coilp_f4_s0 retro_coilp_f4_s1

(a) does the loop converge sooner with neighbours? The current hidden-change exit (a token stops once
    |h_k - h_{k-1}| / |h_{k-1}| < thr, as in LM.forward(exit_eps=...)) on RETRO Coil+ vs the same Coil+ without
    neighbours (base_coilp_*), measured relative to each model's own R=4 bpc.
(b) is neighbour agreement a cheap exit signal? A per-token loop budget decided before the loops from the
    precomputed neighbours: tokens whose score >= the q-quantile run r_lo loops, the rest R_hi. Scores:
      vote   top probability of the softmax(-D / T_enc)-weighted vote of the neighbours' next bytes (T_enc learned
             by the model's RetroEnc; this vote is already computed inside RetroEnc, so the signal is free)
      d0     minus the nearest-neighbour distance
      alive  (pointer-following models only) fraction of pointers still matching the text
    Controls: the same budgets for a random q fraction of tokens, and an oracle that picks the q fraction whose
    CE at fixed depth r_lo is closest to the CE at R_hi (uses the targets: an upper bound for any per-token signal).
    hybrid: confident tokens get r_lo, the others run the hidden-change exit up to Rmax.

All criteria use the model's real per-token exit (same as LM.forward): a stopped token keeps its state, later loops
still compute every token's keys/values from its (frozen) state, so later tokens attend to states of mixed depth.
Avg loops counts only the loops a token is active (the project's convention in exit_sweep.py / decode.py).
Same eval windows as retro.py train (8 x 64 windows of 128 bytes, rng 1234) and the same precomputed neighbours;
pointer-following models get follow(..., v) exactly as retro.py train evaluates them.
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from coil.model import LM

p = argparse.ArgumentParser()
p.add_argument("runs", nargs="+")
p.add_argument("--root", default="/home/user/coil", help="main checkout holding data/, runs_retro/, results/r12_retro/")
p.add_argument("--train_data", default="data/wt_train.txt")
p.add_argument("--val_data", default="data/wt_val.txt")
p.add_argument("--store", default="data/retro")
p.add_argument("--dir", default="runs_retro")
p.add_argument("--res", default="results/r12_retro")
p.add_argument("--out", default="results/r13_retro_exit")
p.add_argument("--threads", type=int, default=1)
p.add_argument("--chunk", type=int, default=128)
p.add_argument("--rlo", default="1,2", help="low budgets tried for confident tokens ('' skips the budget sweep)")
p.add_argument("--qs", default="0.1,0.25,0.4,0.5,0.6,0.75,0.9", help="fractions of tokens given the low budget")
p.add_argument("--hybrid", type=int, default=1)
p.add_argument("--skip_rel", type=int, default=0, help="1: skip the hidden-change sweep (quick budget-only reruns)")
a = p.parse_args()
torch.set_num_threads(a.threads)
P = lambda f: f if os.path.isabs(f) else os.path.join(a.root, f)
tr = np.frombuffer(open(P(a.train_data), "rb").read(), dtype=np.uint8)
va = np.frombuffer(open(P(a.val_data), "rb").read(), dtype=np.uint8)

REL = [0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]
QS = [float(v) for v in a.qs.split(",")]  # fraction of tokens given the low budget


# ------------------------------------------------ copied verbatim from retro.py (it parses its CLI and dispatches
# a subcommand at import time, so it cannot be imported). The R=4 reproduction check below guards the copy.
class RetroEnc(nn.Module):
    def __init__(self, d, m, median_d0, nfeat=2):
        super().__init__()
        self.g = nn.Parameter(torch.full((m, d), 0.5)); self.g._no_muon = True
        self.logT = nn.Parameter(torch.tensor(math.log(median_d0)))
        self.nfeat = nfeat
        self.f = nn.Linear(nfeat, d, bias=False); self.f.weight._no_muon = True
        nn.init.normal_(self.f.weight, std=0.02)
        self.median = median_d0

    def forward(self, E, cont, D):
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
    model = LM(256, d=g.d, ctx=128, kind=g.kind, n_layers=g.n_layers, R=g.R, n_pre=g.n_pre, n_core=g.n_core,
               n_post=g.n_post, Rmin=g.Rmin, Rmax=g.Rmax, kv_share=False, damp=True, modulate=True,
               inject=g.inject, cr=g.cr, cr_rho=0.5, inject_init=g.inject_init, inject_decay=0.65, mlp_act="gelu",
               mlp_topk=0.0, lora_rank=g.lora_rank, deep_sup=g.deep_sup, coil_lora=bool(g.coil_lora))
    fol = getattr(g, "follow", 0)
    return model, (RetroEnc(g.d, g.m, median_d0, 3 if fol else 2) if g.mode == "retro" else None)


def nb_feats(mem, I, D, m):
    cont = mem[np.minimum(I[..., None].astype(np.int64) + np.arange(1, m + 1), len(mem) - 1)]
    return torch.from_numpy(cont.astype(np.int64)), torch.from_numpy(D.astype(np.float32))


def follow(I, D, x, mem, v):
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


def windows(src, starts, ctx):
    x = torch.from_numpy(np.stack([src[s:s + ctx] for s in starts]).astype(np.int64))
    y = torch.from_numpy(np.stack([src[s + 1:s + ctx + 1] for s in starts]).astype(np.int64))
    return x, y
# ------------------------------------------------------------------------------------------------ end of copy


@torch.no_grad()
def pre_states(m, enc, x, I, D, mem, mm):
    """prelude output (= the injection) for every window, with the neighbour feature added to the embedding"""
    out = []
    for c in range(0, len(x), a.chunk):
        xc = x[c:c + a.chunk]
        h = m.tok(xc) + m.pos(torch.arange(xc.shape[1]))
        if enc is not None:
            h = h + enc(m.tok.weight, *nb_feats(mem, I[c:c + a.chunk], D[c:c + a.chunk], mm))
        for blk in m.pre:
            h, _ = blk(h)
        out.append(h)
    return torch.cat(out)


@torch.no_grad()
def run(m, H0, y, R, thr=None, budget=None, deltas=False):
    """per-token CE (nats) and loops with the real per-token exit. budget (N, T) long: max loops per token;
    thr: hidden-change exit. Both may be given (a token stops at whichever comes first)."""
    ces, loops, dl = [], [], np.zeros(R)
    for c in range(0, len(H0), a.chunk):
        inj = H0[c:c + a.chunk]; h = inj; B, T, _ = h.shape
        active = torch.ones(B, T, 1, dtype=torch.bool)
        lu = torch.zeros(B, T)
        bud = budget[c:c + a.chunk] if budget is not None else None
        for k in range(R):
            if bud is not None:
                active = active & (bud > k).unsqueeze(-1)
            if not active.any():
                break  # every later loop would leave all states unchanged: exact
            h_new, _ = m.core_step(h, inj, k, None)
            rel = (h_new - h).norm(dim=-1) / (h.norm(dim=-1) + 1e-6)
            if deltas:
                dl[k] += rel.sum().item()
            h_new = torch.where(active, h_new, h)
            lu += active.squeeze(-1).float()
            if thr is not None:
                active = active & (rel.unsqueeze(-1) >= thr)
            h = h_new
        lg = m.readout(h)
        ces.append(F.cross_entropy(lg.reshape(-1, lg.size(-1)), y[c:c + a.chunk].reshape(-1), reduction="none"))
        loops.append(lu.reshape(-1))
    ce, lo = torch.cat(ces), torch.cat(loops)
    r = {"bpc": ce.mean().item() / math.log(2), "avg_loops": lo.mean().item()}
    if deltas:
        r["mean_rel_change_per_loop"] = (dl / y.numel()).tolist()
    return r, ce, lo


def signals(enc, I, D, mem, median, follow_model):
    """per-token confidence scores (higher = more confident), flat (N*T,)"""
    Dt = torch.from_numpy(D.astype(np.float32)); It = torch.from_numpy(I.astype(np.int64))
    T = enc.logT.exp().item() if enc is not None else median
    w = torch.softmax(-Dt / T, -1)
    nxt = torch.from_numpy(mem[np.minimum(It.numpy() + 1, len(mem) - 1)].astype(np.int64))
    vote = torch.zeros(*w.shape[:2], 256).scatter_add_(2, nxt, w).max(-1).values
    s = {"vote": vote.reshape(-1), "d0": -Dt.min(-1).values.reshape(-1)}
    if follow_model:
        s["alive"] = (Dt < 1e3).float().mean(-1).reshape(-1) + 1e-3 * vote.reshape(-1)  # tie-break by vote
    return s, T


def pick(score, q):
    """bool (N*T,): the q fraction of tokens with the highest score (ties broken by index, deterministic)"""
    n = int(round(q * len(score)))
    order = torch.argsort(score, descending=True, stable=True)
    sel = torch.zeros(len(score), dtype=torch.bool); sel[order[:n]] = True
    return sel


def frontier_needed(points, ref, tol):
    """min avg loops among points with bpc <= ref + tol"""
    ok = [p_["avg_loops"] for p_ in points if p_["bpc"] <= ref + tol]
    return min(ok) if ok else None


def main():
    meta = json.load(open(os.path.join(P(a.store), "meta.json")))
    ctx, nA, median = meta["ctx"], meta["A_bytes"], meta["median_d0"]
    A = tr[:nA]
    st = np.array(meta["val_starts"]["ev"]); x, y = windows(va, st, ctx)
    I0 = np.load(os.path.join(P(a.store), "ev_I.npy")); D0 = np.load(os.path.join(P(a.store), "ev_D.npy"))
    os.makedirs(a.out, exist_ok=True)
    for name in a.runs:
        t0 = time.time()
        j = json.load(open(os.path.join(P(a.res), name + ".json"))); g = argparse.Namespace(**j["args"])
        model, enc = make_model(g, median)
        sd = torch.load(os.path.join(P(a.dir), name + ".pt"), map_location="cpu")
        model.load_state_dict(sd["model"]); model.eval()
        if enc is not None:
            enc.load_state_dict(sd["enc"]); enc.eval()
        fol = getattr(g, "follow", 0)
        I, D = (I0, D0)
        searched = None
        if fol:
            I, D, searched = follow(I0, D0, x.numpy(), A, fol)
        R0, Rmax = g.R, g.Rmax
        out = {"name": name, "mode": g.mode, "follow": fol, "searched_frac": searched, "trained_R": R0, "Rmax": Rmax,
               "bpc_r12_json": j["res"]["bpc"], "depth_sweep_r12_json": j["res"].get("depth_sweep")}
        # consistency: the model's own forward at R=4 (as retro.py logprobs) and this script's loop
        with torch.no_grad():
            lps = []
            for c in range(0, len(x), 64):
                xa = enc(model.tok.weight, *nb_feats(A, I[c:c + 64], D[c:c + 64], g.m)) if enc is not None else None
                lps.append(F.log_softmax(model(x[c:c + 64], R=R0, x_add=xa), -1).reshape(-1, 256))
            ref_fwd = F.nll_loss(torch.cat(lps), y.reshape(-1)).item() / math.log(2)
            # LM.forward's own exit at eps=0.1 vs this script's
            lps, lus = [], []
            for c in range(0, len(x), 64):
                xa = enc(model.tok.weight, *nb_feats(A, I[c:c + 64], D[c:c + 64], g.m)) if enc is not None else None
                lg, stt = model(x[c:c + 64], R=Rmax, x_add=xa, exit_eps=0.1)
                lps.append(F.log_softmax(lg, -1).reshape(-1, 256)); lus.append(stt["loops_used"])
            fwd_exit = {"bpc": F.nll_loss(torch.cat(lps), y.reshape(-1)).item() / math.log(2), "avg_loops": float(np.mean(lus))}
        H0 = pre_states(model, enc, x, I, D, A, g.m)
        fixed, CE = {}, {}
        for R in range(1, Rmax + 1):
            r, ce, _ = run(model, H0, y, R, deltas=(R == Rmax))
            fixed[R] = r; CE[R] = ce
        out["check"] = {"bpc_LM_forward_R4": ref_fwd, "bpc_this_script_R4": fixed[R0]["bpc"],
                        "LM_forward_exit_eps0.1_Rmax": fwd_exit}
        r_exit, _, _ = run(model, H0, y, Rmax, thr=0.1)
        out["check"]["this_script_exit_eps0.1_Rmax"] = r_exit
        print(f"{name}: R={R0} json {j['res']['bpc']:.4f} LM.forward {ref_fwd:.4f} here {fixed[R0]['bpc']:.4f} | "
              f"exit 0.1: LM.forward {fwd_exit['bpc']:.4f}/{fwd_exit['avg_loops']:.3f} here "
              f"{r_exit['bpc']:.4f}/{r_exit['avg_loops']:.3f}", flush=True)
        out["fixed"] = {str(R): v for R, v in fixed.items()}
        ref = fixed[R0]["bpc"]
        print("  fixed " + " ".join(f"R{R} {v['bpc']:.4f}" for R, v in fixed.items()), flush=True)
        # (a) hidden-change exit, caps R0 and Rmax
        rel = {}
        for cap in (() if a.skip_rel else sorted({R0, Rmax})):
            rel[str(cap)] = {}
            for thr in REL:
                r, _, lo = run(model, H0, y, cap, thr=thr)
                r["loops_hist"] = (torch.bincount(lo.long(), minlength=cap + 1)[1:].float() / lo.numel()).tolist()
                rel[str(cap)][str(thr)] = r
            print(f"  rel cap {cap}: " + " ".join(f"{t}:{v['bpc']:.4f}/{v['avg_loops']:.2f}" for t, v in rel[str(cap)].items()), flush=True)
        out["rel"] = rel
        # signals + how they relate to per-token depth gain (exact fixed-depth CEs)
        S, Tv = signals(enc, I, D, A, median, bool(fol))
        out["vote_T"] = Tv
        gain = (CE[1] - CE[R0]) / math.log(2)  # bits saved per token by R0 loops instead of 1
        _, _, lo_rel = run(model, H0, y, Rmax, thr=0.1)
        bins = {}
        for sn, sv in S.items():
            qe = torch.quantile(sv, torch.tensor([0.2, 0.4, 0.6, 0.8]))
            b = torch.bucketize(sv, qe)
            bins[sn] = [{"bin": i, "score_mean": sv[b == i].mean().item(), "bpc_R1": CE[1][b == i].mean().item() / math.log(2),
                         f"bpc_R{R0}": CE[R0][b == i].mean().item() / math.log(2),
                         "depth_gain_bits": gain[b == i].mean().item(),
                         "rel0.1_avg_loops": lo_rel[b == i].mean().item()} for i in range(5)]
            sp = lambda u, v: float(np.corrcoef(np.argsort(np.argsort(u.numpy())), np.argsort(np.argsort(v.numpy())))[0, 1])
            bins[sn + "_spearman"] = {"vs_depth_gain": sp(sv, gain), "vs_rel0.1_loops": sp(sv, lo_rel)}
        out["signal_bins"] = bins
        json.dump(out, open(os.path.join(a.out, name + ".json"), "w"), indent=1)  # partial: (a) and the signals
        print("  signal vs depth gain (spearman): " + " ".join(f"{k}:{bins[k + '_spearman']['vs_depth_gain']:.3f}"
                                                              for k in S), flush=True)
        # (b) budgets from neighbour confidence, with random and oracle controls
        N = y.numel()
        rng = torch.Generator().manual_seed(0); rnd = torch.rand(N, generator=rng)
        bud = {}
        for rlo in [int(v) for v in a.rlo.split(",") if v]:
            scores = dict(S)
            scores["random"] = rnd
            scores["oracle"] = -(CE[rlo] - CE[R0])  # the tokens losing least from r_lo loops (uses targets)
            for sn, sv in scores.items():
                key = f"{sn}_rlo{rlo}_rhi{R0}"; bud[key] = {}
                for q in QS:
                    sel = pick(sv, q)
                    budget = torch.where(sel, rlo, R0).reshape(y.shape)
                    r, _, _ = run(model, H0, y, R0, budget=budget)
                    # what it would give if tokens did not interact (per-token picks from the two fixed-depth runs):
                    # the gap to r["bpc"] is the cost of later tokens attending to states of mixed depth
                    r["bpc_if_independent"] = torch.where(sel, CE[rlo], CE[R0]).mean().item() / math.log(2)
                    bud[key][str(q)] = r
                print(f"  {key}: " + " ".join(f"{q}:{v['bpc']:.4f}/{v['avg_loops']:.2f}" for q, v in bud[key].items()), flush=True)
                out["budget"] = bud; json.dump(out, open(os.path.join(a.out, name + ".json"), "w"), indent=1)
        out["budget"] = bud
        # hybrid: confident tokens capped at 1 loop, the rest hidden-change exit up to Rmax
        hyb = {}
        main_sig = "alive" if fol else "vote"
        for q in ((0.25, 0.5) if a.hybrid else ()):
            sel = pick(S[main_sig], q)
            budget = torch.where(sel, 1, Rmax).reshape(y.shape)
            for thr in (0.05, 0.1, 0.2, 0.3):
                r, _, _ = run(model, H0, y, Rmax, thr=thr, budget=budget)
                hyb[f"{main_sig}_q{q}_rel{thr}"] = r
        out["hybrid"] = hyb
        print("  hybrid: " + " ".join(f"{k}:{v['bpc']:.4f}/{v['avg_loops']:.2f}" for k, v in hyb.items()), flush=True)
        # summary: loops needed to stay within tol of the model's own R0 bpc
        fams = {"fixed": [fixed[R] for R in range(1, R0 + 1)],
                "rel_cap%d" % Rmax: list(rel.get(str(Rmax), {}).values()), "rel_cap%d" % R0: list(rel.get(str(R0), {}).values()),
                "hybrid": list(hyb.values())}
        for key, v in bud.items():
            fams[key] = list(v.values()) + [fixed[R0]]
        summ = {}
        for tol in (0.001, 0.002, 0.005, 0.01):
            summ[str(tol)] = {f: frontier_needed(pts, ref, tol) for f, pts in fams.items()}
        out["loops_needed_within_tol_of_R%d" % R0] = summ
        out["ref_bpc"] = ref
        out["time_s"] = time.time() - t0
        for tol in ("0.002", "0.005"):
            print(f"  within {tol} of {ref:.4f}: " + " ".join(
                f"{f}:{'-' if v is None else f'{v:.2f}'}" for f, v in summ[tol].items()), flush=True)
        json.dump(out, open(os.path.join(a.out, name + ".json"), "w"), indent=1)
        print(f"  done {name} in {time.time() - t0:.0f}s", flush=True)


def pareto_at(points, L):
    """bpc at avg loops L by linear interpolation along the family's Pareto front (None outside its range)"""
    pts = sorted((q["avg_loops"], q["bpc"]) for q in points)
    front, best = [], float("inf")
    for lo, b in pts:
        if b < best - 1e-12:
            front.append((lo, b)); best = b
    if not front or L < front[0][0] - 1e-9:
        return None
    if L >= front[-1][0]:
        return front[-1][1]
    for (l0, b0), (l1, b1) in zip(front, front[1:]):
        if l0 <= L <= l1:
            return b0 + (b1 - b0) * (L - l0) / (l1 - l0)


def families(j):
    R0, Rm = j["trained_R"], j["Rmax"]
    F_ = {"fixed": [j["fixed"][str(r)] for r in range(1, Rm + 1)],
          f"rel_cap{Rm}": list(j["rel"].get(str(Rm), {}).values()), f"rel_cap{R0}": list(j["rel"].get(str(R0), {}).values())}
    for k, v in (j.get("budget") or {}).items():
        F_[k] = list(v.values()) + [j["fixed"][str(R0)]]
    if j.get("hybrid"):
        F_["hybrid"] = list(j["hybrid"].values())
    return F_


def summary():
    """markdown tables from the saved jsons (python retro_exit.py summary)"""
    names = ["retro_coilp_s0", "retro_coilp_s1", "retro_coilp_f4_s0", "retro_coilp_f4_s1", "base_coilp_s0", "base_coilp_s1"]
    J = {n: json.load(open(os.path.join(a.out, n + ".json"))) for n in names if os.path.exists(os.path.join(a.out, n + ".json"))}
    f = lambda v: "-" if v is None else f"{v:.4f}"
    print("### 표 1. 고정 깊이 bpc (일관성 확인: r12 json / LM.forward / 이 스크립트, R=4)\n")
    print("| 모델 | " + " | ".join(f"R={r}" for r in range(1, 7)) + " | R1−R4 | 확인 |")
    print("|---|" + "---|" * 8)
    for n, j in J.items():
        fx = j["fixed"]
        print(f"| {n} | " + " | ".join(f"{fx[str(r)]['bpc']:.4f}" for r in range(1, 7)) +
              f" | {fx['1']['bpc'] - fx['4']['bpc']:.4f} | {j['bpc_r12_json']:.4f} / {j['check']['bpc_LM_forward_R4']:.4f} / {fx['4']['bpc']:.4f} |")
    print("\n### 표 2. 은닉 변화 종료, 상한 6 (bpc / 평균 루프), 열은 ε\n")
    thr = list(next(j["rel"]["6"] for j in J.values() if "6" in j["rel"]).keys())
    print("| 모델 | " + " | ".join(thr) + " |\n|---|" + "---|" * len(thr))
    for n, j in J.items():
        if "6" in j["rel"]:
            print(f"| {n} | " + " | ".join(f"{v['bpc']:.4f} / {v['avg_loops']:.2f}" for v in j["rel"]["6"].values()) + " |")
    print("\n### 루프별 평균 상대 은닉 변화 |h_k − h_{k−1}| / |h_{k−1}| (R=6, 루프 1..6)\n")
    for n, j in J.items():
        print(f"- {n}: " + ", ".join(f"{v:.3f}" for v in j["fixed"]["6"]["mean_rel_change_per_loop"]))
    for n, j in J.items():
        h = j["rel"].get("6", {}).get("0.4", {}).get("loops_hist")
        if h:
            print(f"- {n} ε=0.4의 루프 수 분포(1..6루프 비율): " + ", ".join(f"{v:.3f}" for v in h))
    print("\n### 표 3. 자기 R=4 bpc + tol 안에 드는 최소 평균 루프 (가설 a)\n")
    for tol in ("0.002", "0.005"):
        print(f"\ntol {tol}\n\n| 모델 | 고정 깊이 | 은닉 변화 상한 4 | 은닉 변화 상한 6 |\n|---|---|---|---|")
        for n, j in J.items():
            s_ = j.get("loops_needed_within_tol_of_R4", {}).get(tol, {})
            print(f"| {n} | " + " | ".join("-" if s_.get(k) is None else f"{s_[k]:.2f}" for k in ("fixed", "rel_cap4", "rel_cap6")) + " |")
    Ls = (1.5, 2.0, 2.5, 3.0, 3.5)
    print("\n### 표 4. 같은 평균 루프 L에서의 bpc (가설 b). 각 기준의 파레토 곡선을 선형 보간, fixed의 정수 사이 값은 참고선\n")
    for n, j in J.items():
        if not j.get("budget"):
            continue
        print(f"\n{n}\n\n| 기준 | " + " | ".join(f"L={L}" for L in Ls) + " |\n|---|" + "---|" * len(Ls))
        for k, pts in families(j).items():
            print(f"| {k} | " + " | ".join(f(pareto_at(pts, L)) for L in Ls) + " |")
    print("\n### 표 5. 깊이 섞임 비용: 실제 bpc 대 토큰끼리 영향이 없다고 칠 때(고정 깊이 실행에서 토큰별로 골라 붙임), q=0.5\n")
    J5 = dict(J)
    mc = os.path.join(a.out, "s0_mixcheck", "retro_coilp_s0.json")
    if os.path.exists(mc):
        J5["retro_coilp_s0 (s0_mixcheck)"] = json.load(open(mc))
    for n, j in J5.items():
        for k, v in (j.get("budget") or {}).items():
            r = v.get("0.5")
            if r and "bpc_if_independent" in r:
                print(f"- {n} {k}: 실제 {r['bpc']:.4f}, 독립 가정 {r['bpc_if_independent']:.4f}, "
                      f"섞임 비용 {r['bpc'] - r['bpc_if_independent']:+.4f} (평균 루프 {r['avg_loops']:.2f})")
    print("\n### 신호와 토큰별 깊이 이득 CE(R=1) − CE(R=4)의 순위 상관(Spearman), vote 5분위\n")
    for n, j in J.items():
        sb = j["signal_bins"]
        print(f"- {n}: " + ", ".join(f"{k[:-9]} {v['vs_depth_gain']:+.3f}" for k, v in sb.items() if k.endswith("_spearman")))
    for n, j in J.items():
        print(f"\n{n} vote 5분위: " + "; ".join(f"vote {b['score_mean']:.2f}: R=1 bpc {b['bpc_R1']:.3f}, 이득 {b['depth_gain_bits']:.4f}"
                                                  for b in j["signal_bins"]["vote"]))


summary() if a.runs == ["summary"] else main()
