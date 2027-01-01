"""GPU (or Intel XPU / CPU) pretraining for dense, loop and Coil on tokenized FineWeb-Edu.

Resumable: checkpoints to --out/ckpt.pt every --ckpt_every steps and resumes from it automatically,
so it survives Kaggle/Colab session limits.

Example (matched pair, ~60M unique params, GPT-2 vocab):
  python train_gpu.py --preset 60m --kind dense --n_layers 8           --out runs/d8
  python train_gpu.py --preset 60m --kind coil  --n_pre 2 --n_core 4 --n_post 2 \
                      --R 2 --Rmin 1 --Rmax 3 --inject 1 --cr 1.0       --out runs/c242
See README for presets and the 1B configuration.
"""
import argparse, json, math, os, random, time
from contextlib import nullcontext
import numpy as np
import torch
import torch.nn.functional as F
from coil.model import LM

PRESETS = {  # width, heads, context, tokens per optimizer step, peak lr
    "smoke": dict(d=64, nh=4, ctx=128, batch_tokens=4096, lr=3e-3),
    "60m": dict(d=512, nh=8, ctx=1024, batch_tokens=262144, lr=1.5e-3),
    "150m": dict(d=768, nh=12, ctx=1024, batch_tokens=262144, lr=1e-3),
    "400m": dict(d=1024, nh=16, ctx=1024, batch_tokens=524288, lr=6e-4),
    "1b": dict(d=2048, nh=16, ctx=1024, batch_tokens=524288, lr=3e-4),
}

p = argparse.ArgumentParser()
p.add_argument("--preset", default="60m", choices=PRESETS)
p.add_argument("--kind", default="coil", choices=["dense", "loop", "coil"])
p.add_argument("--n_layers", type=int, default=8)
p.add_argument("--n_pre", type=int, default=2)
p.add_argument("--n_core", type=int, default=4)
p.add_argument("--n_post", type=int, default=2)
p.add_argument("--R", type=int, default=2)
p.add_argument("--Rmin", type=int, default=1)
p.add_argument("--Rmax", type=int, default=3)
p.add_argument("--elastic", type=int, default=1)
p.add_argument("--inject", type=int, default=1)
p.add_argument("--damp", type=int, default=1)
p.add_argument("--modulate", type=int, default=1)
p.add_argument("--kv_share", type=int, default=0)
p.add_argument("--cr", type=float, default=1.0)
p.add_argument("--cr_rho", type=float, default=0.5)
p.add_argument("--inject_init", type=float, default=0.0)
p.add_argument("--elastic_pR", type=float, default=0.0)
p.add_argument("--mlp_act", default="gelu", choices=["gelu", "relu2"])
p.add_argument("--mlp_topk", type=float, default=0.0)
p.add_argument("--deep_sup", type=float, default=0.0, help="coil: weight of per-loop CE through coda+head (Coil+)")
p.add_argument("--deep_sup_frac", type=float, default=0.25, help="fraction of positions used for the per-loop CE")
p.add_argument("--coil_lora", type=int, default=0, help="coil: per-loop LoRA on every core linear (Coil+)")
p.add_argument("--lora_rank", type=int, default=8)
p.add_argument("--muon_legacy", type=int, default=0, help="1: per-loop gain/gate vectors also go to Muon (runs before 2027-01-01)")
p.add_argument("--opt", default="adamw", choices=["adamw", "muon"])
p.add_argument("--muon_lr", type=float, default=0.02)
p.add_argument("--tokens", type=float, default=1e9, help="total training tokens")
p.add_argument("--micro_bs", type=int, default=8, help="sequences per micro-batch")
p.add_argument("--lr", type=float, default=None)
p.add_argument("--warmup", type=int, default=200)
p.add_argument("--data", default="data/fwe")
p.add_argument("--out", default="runs/gpu")
p.add_argument("--eval_every", type=int, default=250)
p.add_argument("--eval_batches", type=int, default=20)
p.add_argument("--ckpt_every", type=int, default=250)
p.add_argument("--compile", type=int, default=0)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--device", default="auto")
p.add_argument("--max_hours", type=float, default=0, help="stop training after this many hours (0 = no limit), then run the final eval")
p.add_argument("--xpu_sdpa", default="math", choices=["math", "fused"],
               help="xpu only: attention kernel. math = aten math op (fast on Arc 140V), fused = torch default")
a = p.parse_args()
cfg = PRESETS[a.preset]
lr_peak = a.lr or cfg["lr"]

# ---------------- device / precision ----------------
if a.device == "auto":
    dev = "cuda" if torch.cuda.is_available() else ("xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu")
else:
    dev = a.device
if dev == "cuda":
    # T4 (sm75) reports bf16 as supported but only emulates it: no tensor cores, no fused attention -> ~10x slower.
    bf16 = torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
elif dev == "xpu":
    bf16 = True
    if a.xpu_sdpa == "math":
        # torch 2.16 on Arc 140V (Xe2): the fused SDPA backward runs a generic oneDNN kernel that takes ~86% of
        # the step and grows superlinearly with batch (micro_bs 8: 475 tok/s). sdpa_kernel(MATH) is ignored on
        # XPU, so call the aten math op directly: 6.7k tok/s, same or lower bf16 error vs fp32 than fused.
        _sdpa_math = torch.ops.aten._scaled_dot_product_attention_math

        def _sdpa_xpu(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
            return _sdpa_math(q, k, v, attn_mask, dropout_p, is_causal, scale=scale)[0]

        F.scaled_dot_product_attention = _sdpa_xpu
else:
    bf16 = False
amp_dtype = torch.bfloat16 if bf16 else torch.float16
use_amp = dev in ("cuda", "xpu")
ctx_amp = torch.autocast(device_type=dev, dtype=amp_dtype) if use_amp else nullcontext()
scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda" and not bf16))

torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
os.makedirs(a.out, exist_ok=True)

# ---------------- data ----------------
train = np.memmap(os.path.join(a.data, "train.bin"), dtype=np.uint16, mode="r")
val = np.memmap(os.path.join(a.data, "val.bin"), dtype=np.uint16, mode="r")
T = cfg["ctx"]
rng = np.random.default_rng(a.seed)


def get_batch(src, bs, r):
    ix = r.integers(0, len(src) - T - 1, bs)
    x = torch.from_numpy(np.stack([src[i:i + T].astype(np.int64) for i in ix]))
    y = torch.from_numpy(np.stack([src[i + 1:i + T + 1].astype(np.int64) for i in ix]))
    if dev == "cuda":
        return x.pin_memory().to(dev, non_blocking=True), y.pin_memory().to(dev, non_blocking=True)
    return x.to(dev), y.to(dev)


# ---------------- model ----------------
VOCAB = 50304  # GPT-2 50257 padded to a multiple of 64
model = LM(VOCAB, d=cfg["d"], nh=cfg["nh"], ctx=T, kind=a.kind, n_layers=a.n_layers,
           n_pre=a.n_pre, n_core=a.n_core, n_post=a.n_post, R=a.R, Rmin=a.Rmin, Rmax=a.Rmax,
           kv_share=bool(a.kv_share), damp=bool(a.damp), modulate=bool(a.modulate), inject=a.inject,
           cr=a.cr if a.kind != "dense" else 0.0, cr_rho=a.cr_rho, inject_init=a.inject_init, mlp_act=a.mlp_act, mlp_topk=a.mlp_topk,
           deep_sup=a.deep_sup, deep_sup_frac=a.deep_sup_frac, coil_lora=bool(a.coil_lora), lora_rank=a.lora_rank).to(dev)
n_params = model.n_params()
eff_layers = a.n_layers if a.kind == "dense" else a.n_pre + a.R * a.n_core + a.n_post
non_emb = n_params - model.tok.weight.numel() - model.pos.weight.numel()
mean_R = (a.Rmin + a.Rmax) / 2 if (a.kind != "dense" and a.elastic) else a.R
mean_layers = a.n_layers if a.kind == "dense" else a.n_pre + mean_R * a.n_core + a.n_post
flops_per_token = 6 * (12 * cfg["d"] ** 2 * mean_layers + VOCAB * cfg["d"])  # training matmul FLOPs, approx.
print(f"device={dev} amp={'bf16' if bf16 else ('fp16' if use_amp else 'fp32')} params={n_params/1e6:.1f}M "
      f"non-emb={non_emb/1e6:.1f}M effective_layers={eff_layers} ~{flops_per_token/1e9:.2f} GFLOP/token"
      + (f" sdpa={a.xpu_sdpa}" if dev == "xpu" else ""), flush=True)

if a.opt == "muon":
    from coil.muon import Muon, split_params
    mp, ap = split_params(model, legacy=bool(a.muon_legacy))
    opts = [Muon(mp, lr=a.muon_lr), torch.optim.AdamW(ap, lr=lr_peak, betas=(0.9, 0.95), weight_decay=0.0, fused=(dev == "cuda"))]
else:
    decay = [p_ for n, p_ in model.named_parameters() if p_.dim() >= 2]
    no_decay = [p_ for n, p_ in model.named_parameters() if p_.dim() < 2]
    opts = [torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                              lr=lr_peak, betas=(0.9, 0.95), fused=(dev == "cuda"))]
for o in opts:
    for g_ in o.param_groups: g_["base_lr"] = g_["lr"]
fwd = torch.compile(model) if a.compile else model

micro_tokens = a.micro_bs * T
accum = max(1, cfg["batch_tokens"] // micro_tokens)
steps = max(1, int(a.tokens // (accum * micro_tokens)))
print(f"tokens/step={accum*micro_tokens:,} accum={accum} steps={steps:,}", flush=True)

step, log_path, ckpt_path = 0, os.path.join(a.out, "log.jsonl"), os.path.join(a.out, "ckpt.pt")
if os.path.exists(ckpt_path):
    ck = torch.load(ckpt_path, map_location=dev)
    model.load_state_dict(ck["model"]); [o.load_state_dict(sd) for o, sd in zip(opts, ck["opt"])]; step = ck["step"]
    rng = np.random.default_rng(a.seed + step)
    print(f"resumed from step {step}", flush=True)
json.dump({"args": vars(a), "preset": cfg, "params": n_params, "non_emb": non_emb, "eff_layers": eff_layers,
           "device": dev}, open(os.path.join(a.out, "config.json"), "w"), indent=1)


def lr_at(s):
    if s < a.warmup:
        return lr_peak * (s + 1) / a.warmup
    return lr_peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - a.warmup) / max(1, steps - a.warmup)))))


@torch.no_grad()
def evaluate(R=None, eps=None, nb=None):
    model.eval(); er = np.random.default_rng(1234); tot, lu = 0.0, []
    for _ in range(nb or a.eval_batches):
        x, y = get_batch(val, a.micro_bs, er)
        with ctx_amp:
            if a.kind == "dense":
                lg = model(x)
            elif eps is not None:
                lg, st = model(x, R=R, exit_eps=eps); lu.append(st["loops_used"])
            else:
                lg = model(x, R=R)
        tot += F.cross_entropy(lg.float().view(-1, lg.size(-1)), y.view(-1)).item()
    model.train()
    return tot / (nb or a.eval_batches), (float(np.mean(lu)) if lu else None)


model.train(); t0 = time.time(); tok_seen = 0; truncated = False
while step < steps:
    if a.max_hours and time.time() - t0 > a.max_hours * 3600:
        truncated = True
        print(f"time limit reached at step {step}/{steps}", flush=True)
        break
    for o in opts:
        for g_ in o.param_groups: g_["lr"] = g_["base_lr"] * lr_at(step) / lr_peak
    if a.kind != "dense" and a.elastic:
        R = a.R if random.random() < a.elastic_pR else random.randint(a.Rmin, a.Rmax)
    else:
        R = None
    loss_acc = 0.0
    for _ in range(accum):
        x, y = get_batch(train, a.micro_bs, rng)
        with ctx_amp:
            if a.kind != "dense" and a.deep_sup > 0:
                loss = fwd(x, R=R, targets=y)  # CE + deep supervision + contraction reg, computed in the model
            else:
                lg = fwd(x, R=R) if a.kind != "dense" else fwd(x)
                loss = F.cross_entropy(lg.view(-1, lg.size(-1)), y.view(-1))
                if a.kind != "dense" and a.cr > 0:
                    loss = loss + a.cr * model.aux
        scaler.scale(loss / accum).backward(); loss_acc += loss.item() / accum
    for o in opts: scaler.unscale_(o)
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
    for o in opts: scaler.step(o)
    scaler.update()
    for o in opts: o.zero_grad(set_to_none=True)
    step += 1; tok_seen += accum * micro_tokens
    if step % 10 == 0:
        el = time.time() - t0
        print(f"step {step}/{steps} loss {loss_acc:.4f} gn {gn:.2f} lr {lr_at(step):.2e} "
              f"{tok_seen/el/1e3:.1f}k tok/s", flush=True)
    if step % a.eval_every == 0 or step == steps:
        vl, _ = evaluate(R=a.R if a.kind != "dense" else None)
        rec = dict(step=step, tokens=step * accum * micro_tokens, train_loss=loss_acc, val_loss=vl,
                   gn=gn, elapsed=time.time() - t0)
        open(log_path, "a").write(json.dumps(rec) + "\n"); print("EVAL", rec, flush=True)
    if step % a.ckpt_every == 0 or step == steps:
        torch.save({"model": model.state_dict(), "opt": [o.state_dict() for o in opts], "step": step}, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)

# ---------------- final eval ----------------
res = {"val_loss": evaluate(R=a.R if a.kind != "dense" else None, nb=4 * a.eval_batches)[0]}
if a.kind != "dense":
    res["depth_sweep"] = {R: evaluate(R=R, nb=2 * a.eval_batches)[0] for R in range(1, 2 * a.Rmax + 1)}
    res["exit"] = {}
    for eps in [0.05, 0.1, 0.2, 0.3]:
        vl, lu = evaluate(R=a.Rmax, eps=eps, nb=2 * a.eval_batches)
        res["exit"][eps] = {"val_loss": vl, "avg_loops": lu}
json.dump({"params": n_params, "non_emb": non_emb, "eff_layers": eff_layers, "steps": step, "planned_steps": steps,
           "tokens": step * accum * micro_tokens, "truncated": truncated, "train_hours": (time.time() - t0) / 3600, "res": res}, open(os.path.join(a.out, "final.json"), "w"), indent=1)
torch.save(model.state_dict(), os.path.join(a.out, "model.pt"))
print("FINAL", json.dumps(res), flush=True)
