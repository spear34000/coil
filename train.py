import argparse, json, math, random, time, os
import numpy as np
import torch
import torch.nn.functional as F
from coil.model import LM

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--kind", default="coil")
p.add_argument("--n_layers", type=int, default=6)
p.add_argument("--n_pre", type=int, default=1, help="looped kinds: unique prelude blocks")
p.add_argument("--n_core", type=int, default=1, help="looped kinds: blocks in the shared core (one loop = all of them)")
p.add_argument("--n_post", type=int, default=1, help="looped kinds: unique coda blocks")
p.add_argument("--R", type=int, default=4)
p.add_argument("--Rmin", type=int, default=2)
p.add_argument("--Rmax", type=int, default=6)
p.add_argument("--elastic", type=int, default=1)
p.add_argument("--kv_share", type=int, default=0)
p.add_argument("--damp", type=int, default=1)
p.add_argument("--modulate", type=int, default=1)
p.add_argument("--inject", type=int, default=1)
p.add_argument("--d", type=int, default=128)
p.add_argument("--steps", type=int, default=3000)
p.add_argument("--bs", type=int, default=32)
p.add_argument("--ctx", type=int, default=128)
p.add_argument("--lr", type=float, default=2e-3)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--threads", type=int, default=1)
p.add_argument("--data", default="data/tiny.txt")
p.add_argument("--out", default="runs")
p.add_argument("--val_data", default="")
p.add_argument("--cr", type=float, default=0.0)
p.add_argument("--cr_rho", type=float, default=0.5)
p.add_argument("--inject_init", type=float, default=0.0)
p.add_argument("--mlp_act", default="gelu", choices=["gelu", "relu2"])
p.add_argument("--mlp_topk", type=float, default=0.0)
p.add_argument("--opt", default="adamw", choices=["adamw", "muon"])
p.add_argument("--muon_lr", type=float, default=0.02)
p.add_argument("--elastic_pR", type=float, default=0.0, help="in elastic mode, probability of training at the target depth R instead of a random depth")
p.add_argument("--inject_decay", type=float, default=0.65, help="--inject 3: fixed scale inject_init * inject_decay**k at loop k")
p.add_argument("--lora_rank", type=int, default=4, help="rrt: per-loop LoRA rank")
p.add_argument("--huginn_bptt", type=int, default=8, help="huginn: backprop through the last k loops")
p.add_argument("--mor_caps", default="", help="mor: comma-separated training capacities per recursion (default (R-k)/R)")
p.add_argument("--mor_aux", type=float, default=0.1, help="mor: BCE router aux loss weight")
p.add_argument("--ouro_beta", type=float, default=0.1, help="ouro: entropy bonus on the exit distribution")
p.add_argument("--deep_sup", type=float, default=0.0, help="coil: weight of per-loop CE through coda+head")
p.add_argument("--coil_lora", type=int, default=0, help="coil: add per-loop LoRA (rank --lora_rank) on the core")
p.add_argument("--muon_legacy", type=int, default=0, help="1: send per-loop gain/gate vectors to Muon (runs before 2027-01-01)")
p.add_argument("--fw_heads", type=int, default=0,
               help="looped kinds: shared-core heads replaced by decayed fast-weight (retention) heads")
p.add_argument("--lat", type=int, default=1, help="measure b1 latency at the end (turn off when runs share the CPU)")
p.add_argument("--distill", default="", help="dir/name of a train.py run used as a frozen teacher (KD on final-loop logits)")
p.add_argument("--distill_alpha", type=float, default=0.5, help="--distill: loss = (1-a) CE + a KL(teacher || student)")
p.add_argument("--phase2_frac", type=float, default=0.0,
               help="two-phase: first (1-f) of steps at fixed depth R with injection and contraction reg off, "
                    "last f with injection gate reset to inject_init, elastic and cr as configured")
p.add_argument("--neuromod", type=int, default=0,
               help="coil: B6 per-token, per-loop gain on the damped core update (0 off = unchanged code path, 2: ablation, one scalar per loop without context)")
a = p.parse_args()

torch.set_num_threads(a.threads)
torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
if a.val_data:  # byte-level, separate files
    chars = list(range(256))
    tr = np.frombuffer(open(a.data, "rb").read(), dtype=np.uint8).astype(np.int64)
    va = np.frombuffer(open(a.val_data, "rb").read(), dtype=np.uint8).astype(np.int64)
else:
    text = open(a.data).read()
    chars = sorted(set(text)); stoi = {c: i for i, c in enumerate(chars)}
    data = np.array([stoi[c] for c in text], dtype=np.int64)
    n = int(0.9 * len(data)); tr, va = data[:n], data[n:]


def batch(src, bs, rng):
    ix = rng.integers(0, len(src) - a.ctx - 1, bs)
    x = torch.from_numpy(np.stack([src[i:i + a.ctx] for i in ix]))
    y = torch.from_numpy(np.stack([src[i + 1:i + a.ctx + 1] for i in ix]))
    return x, y


model = LM(len(chars), d=a.d, ctx=a.ctx, kind=a.kind, n_layers=a.n_layers, R=a.R,
           n_pre=a.n_pre, n_core=a.n_core, n_post=a.n_post,
           Rmin=a.Rmin, Rmax=a.Rmax, kv_share=bool(a.kv_share), damp=bool(a.damp),
           modulate=bool(a.modulate), inject=a.inject, cr=a.cr, cr_rho=a.cr_rho, inject_init=a.inject_init,
           inject_decay=a.inject_decay, mlp_act=a.mlp_act, mlp_topk=a.mlp_topk, lora_rank=a.lora_rank,
           huginn_bptt=a.huginn_bptt, mor_caps=[float(c) for c in a.mor_caps.split(",")] if a.mor_caps else None,
           mor_aux=a.mor_aux, ouro_beta=a.ouro_beta, deep_sup=a.deep_sup, coil_lora=bool(a.coil_lora),
           neuromod=a.neuromod, fw_heads=a.fw_heads)
if a.opt == "muon":
    from coil.muon import Muon, split_params
    mp, ap = split_params(model, legacy=bool(a.muon_legacy))
    opts = [Muon(mp, lr=a.muon_lr), torch.optim.AdamW(ap, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.95))]
else:
    opts = [torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.1, betas=(0.9, 0.95))]
for o in opts:
    for g in o.param_groups: g["base_lr"] = g["lr"]
teacher = None
if a.distill:
    from coil.retrieval import load_run
    teacher, _tj = load_run(os.path.dirname(a.distill) or ".", os.path.basename(a.distill))
    for q in teacher.parameters(): q.requires_grad_(False)
    print(f"{a.name} teacher {a.distill} params {teacher.n_params()} bpc {_tj['res']['bpc']:.4f}", flush=True)
t_teacher = 0.0
rng = np.random.default_rng(a.seed)
drng = np.random.default_rng(a.seed + 777)  # huginn depth draws, kept apart so batches match other runs
warm = 100
log = {"args": vars(a), "params": model.n_params(), "train": []}
t0 = time.time()
p2_start = int(round(a.steps * (1 - a.phase2_frac))) if a.phase2_frac > 0 else 0
if p2_start > 0:
    model.inject_on = False
    model.cr = 0.0
for step in range(a.steps):
    in_phase1 = step < p2_start
    if p2_start > 0 and step == p2_start:
        model.inject_on = True
        model.cr = a.cr
        if hasattr(model, "ib"):
            with torch.no_grad(): model.ib.fill_(a.inject_init)
        print(f"{a.name} phase 2 from step {step}: injection on", flush=True)
    lr = a.lr * min(1, (step + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
    for o in opts:
        for g in o.param_groups: g["lr"] = g["base_lr"] * lr / a.lr
    x, y = batch(tr, a.bs, rng)
    if in_phase1:
        R = a.R
    elif a.kind == "huginn":
        R = LM.sample_depth(drng, mean=a.R - 1)
    elif a.kind != "dense" and a.elastic:
        R = a.R if random.random() < a.elastic_pR else random.randint(a.Rmin, a.Rmax)
    else:
        R = None
    if teacher is not None:
        tt = time.time()
        with torch.no_grad(): kd = F.log_softmax(teacher(x), -1)
        t_teacher += time.time() - tt
        loss = model(x, R=R, targets=y, kd_logp=kd, kd_alpha=a.distill_alpha)
    else:
        loss = model(x, R=R, targets=y)  # CE + auxiliary terms (contraction reg, MoR router BCE, Ouro exit loss)
    for o in opts: o.zero_grad(set_to_none=True)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
    for o in opts: o.step()
    if step % 250 == 0 or step == a.steps - 1:
        log["train"].append((step, loss.item(), gn, time.time() - t0))
        kdm = f" ce {model.last_ce.item():.4f} kl {model.last_kl.item():.4f} t_teacher {t_teacher:.0f}s" if teacher is not None else ""
        if teacher is not None: log.setdefault("kd", []).append((step, model.last_ce.item(), model.last_kl.item(), t_teacher))
        print(f"{a.name} step {step} loss {loss.item():.4f} gn {gn:.2f} t {time.time()-t0:.0f}s{kdm}", flush=True)
train_time = time.time() - t0

# ---------- eval ----------
model.eval()
erng = np.random.default_rng(1234)
EV = [batch(va, 64, erng) for _ in range(8)]  # fixed val set 8*64*128 = 65k chars


@torch.no_grad()
def evaluate(R=None, eps=None, q=None):
    tot, lu, dl = 0.0, [], None
    for x, y in EV:
        if q is not None:
            logits, st = model(x, R=R, exit_q=q); lu.append(st["loops_used"])
        elif a.kind == "mor":
            logits, st = model(x, R=R, return_stats=True); lu.append(st["loops_used"])
        elif eps is None and a.kind != "dense":
            logits, st = model(x, R=R, return_stats=True); dl = st["deltas"]
        elif eps is not None:
            logits, st = model(x, R=R, exit_eps=eps); lu.append(st["loops_used"]); dl = st["deltas"]
        else:
            logits = model(x)
        tot += F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1)).item()
    bpc = tot / len(EV) / math.log(2)
    return bpc, (float(np.mean(lu)) if lu else None), dl


res = {}
if a.kind == "dense":
    res["bpc"] = evaluate()[0]
else:
    res["bpc"], res["avg_loops"], _ = evaluate(R=a.R)
    res["depth_sweep"] = {}
    for R in [1, 2, 3, 4, 5, 6, 8, 12]:
        b, lu, dl = evaluate(R=R)
        res["depth_sweep"][R] = {"bpc": b, "deltas": dl, "avg_loops": lu}
    res["exit"] = {}
    if a.kind == "ouro":
        for q in [0.3, 0.5, 0.7, 0.9]:
            b, lu, _ = evaluate(R=a.R, q=q)
            res["exit"][f"q{q}"] = {"bpc": b, "avg_loops": lu}
    elif a.kind != "mor":
        for eps in [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7]:
            b, lu, _ = evaluate(R=a.Rmax, eps=eps)
            res["exit"][eps] = {"bpc": b, "avg_loops": lu}
    if a.kind == "coil" and a.damp:
        res["alpha_mean_per_loop"] = torch.sigmoid(model.a).mean(-1).tolist()
    if hasattr(model, "ib"):
        res["inject_gate_mean_per_loop"] = model.ib.mean(-1).tolist()
    if hasattr(model, "isched"):
        res["inject_sched_per_loop"] = model.isched.tolist()
    if a.neuromod:  # gain per loop on one val batch at Rmax: [mean, std over tokens, min, max]
        model.nm_log = []
        with torch.no_grad(): model(EV[0][0], R=a.Rmax)
        res["neuromod_gain_per_loop"], model.nm_log = model.nm_log, None

# CPU latency: full-seq forward, batch 1 (prefill-like), 1 thread
torch.set_num_threads(1)
x1 = EV[0][0][:1]
lat = float("nan")
if a.lat:
    with torch.no_grad():
        for _ in range(3): model(x1)
        t = time.time(); [model(x1) for _ in range(20)]; lat = (time.time() - t) / 20
act = [b.last_active for b in model.modules() if getattr(b, "last_active", None) is not None]
res["mlp_active_frac"] = float(np.mean(act)) if act else None
log.update(res=res, train_time=train_time, fwd_ms_b1=lat * 1000)
if teacher is not None: log["teacher_time"] = t_teacher
os.makedirs(a.out, exist_ok=True)
json.dump(log, open(f"{a.out}/{a.name}.json", "w"), indent=1)
torch.save(model.state_dict(), f"{a.out}/{a.name}.pt")
print("RESULT", a.name, "params", model.n_params(), "bpc", round(res["bpc"], 4), "time", round(train_time), flush=True)
