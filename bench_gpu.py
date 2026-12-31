"""Find where train_gpu.py spends its time on a GPU. Synthetic tokens, no dataset needed.

  python bench_gpu.py            # prints a table of tokens/s per variant and a per-phase breakdown
"""
import json, os, time
import numpy as np
import torch
import torch.nn.functional as F
from coil.model import LM

dev = "cuda"
assert torch.cuda.is_available()
bf16 = torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8
dt = torch.bfloat16 if bf16 else torch.float16
print("torch", torch.__version__, "gpu", torch.cuda.get_device_name(0), "bf16" if bf16 else "fp16", flush=True)
print("sdp flash/mem_eff/math enabled:", torch.backends.cuda.flash_sdp_enabled(),
      torch.backends.cuda.mem_efficient_sdp_enabled(), torch.backends.cuda.math_sdp_enabled(), flush=True)
V, T = 50304, 1024


def build(kind, d=512, nh=8, vocab=V, ctx=T):
    if kind == "dense":
        return LM(vocab, d=d, nh=nh, ctx=ctx, kind="dense", n_layers=8).to(dev)
    return LM(vocab, d=d, nh=nh, ctx=ctx, kind="coil", n_pre=2, n_core=4, n_post=2, R=2, Rmin=1, Rmax=3,
              inject=2, inject_init=0.5, cr=1.0).to(dev)


def sync():
    torch.cuda.synchronize()


def run(name, kind="dense", mbs=8, float_logits=True, compile_=False, vocab=V, sdpa=None, iters=6, phases=False, ctx=T):
    torch.manual_seed(0)
    m = build(kind, vocab=vocab, ctx=ctx)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, fused=True)
    scaler = torch.amp.GradScaler("cuda", enabled=not bf16)
    fwd = torch.compile(m) if compile_ else m
    x = torch.randint(0, vocab, (mbs, ctx), device=dev); y = torch.randint(0, vocab, (mbs, ctx), device=dev)
    ctxs = []
    if sdpa is not None:
        from torch.nn.attention import sdpa_kernel
        ctxs.append(sdpa_kernel(sdpa))
    for c in ctxs: c.__enter__()
    tf = tl = tb = to = 0.0
    try:
        for it in range(iters + 2):
            sync(); t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=dt):
                lg = fwd(x, R=2) if kind != "dense" else fwd(x)
                sync(); t1 = time.perf_counter()
                lgf = lg.float() if float_logits else lg
                loss = F.cross_entropy(lgf.view(-1, lgf.size(-1)), y.view(-1))
                if kind != "dense":
                    loss = loss + m.aux
            sync(); t2 = time.perf_counter()
            scaler.scale(loss).backward()
            sync(); t3 = time.perf_counter()
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            sync(); t4 = time.perf_counter()
            if it >= 2:
                tf += t1 - t0; tl += t2 - t1; tb += t3 - t2; to += t4 - t3
    except torch.cuda.OutOfMemoryError:
        for c in ctxs: c.__exit__(None, None, None)
        print(json.dumps({"name": name, "error": "OOM"}), flush=True); del m, opt; torch.cuda.empty_cache(); return None
    for c in ctxs: c.__exit__(None, None, None)
    tot = tf + tl + tb + to
    tps = iters * mbs * ctx / tot
    mem = torch.cuda.max_memory_allocated() / 2**30
    row = dict(name=name, tok_s=round(tps), fwd_ms=round(tf / iters * 1e3, 1), loss_ms=round(tl / iters * 1e3, 1),
               bwd_ms=round(tb / iters * 1e3, 1), opt_ms=round(to / iters * 1e3, 1), peak_GiB=round(mem, 2))
    print(json.dumps(row), flush=True)
    del m, opt; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    return row


# data loader cost (memmap random reads, as in train_gpu.get_batch)
path = "/tmp/fake_tokens.bin"
if not os.path.exists(path):
    np.random.randint(0, V, size=200_000_000, dtype=np.uint16).tofile(path)
mm = np.memmap(path, dtype=np.uint16, mode="r")
r = np.random.default_rng(0)
t0 = time.perf_counter()
for _ in range(20):
    ix = r.integers(0, len(mm) - T - 1, 8)
    xb = torch.from_numpy(np.stack([mm[i:i + T].astype(np.int64) for i in ix])).pin_memory().to(dev, non_blocking=True)
sync()
print(json.dumps({"name": "get_batch mbs8", "ms": round((time.perf_counter() - t0) / 20 * 1e3, 2)}), flush=True)

from torch.nn.attention import SDPBackend
rows = []
for args in [
    dict(name="dense8 fp16 baseline", kind="dense"),
    dict(name="dense8 compile", kind="dense", compile_=True),
    dict(name="dense8 mbs16", kind="dense", mbs=16),
    dict(name="dense8 mbs32", kind="dense", mbs=32),
    dict(name="dense8 vocab8192", kind="dense", vocab=8192),
    dict(name="dense8 ctx256 mbs32", kind="dense", ctx=256, mbs=32),
    dict(name="dense8 vocab8192 ctx256 mbs32", kind="dense", vocab=8192, ctx=256, mbs=32),
    dict(name="dense8 vocab8192 ctx256 mbs32 compile", kind="dense", vocab=8192, ctx=256, mbs=32, compile_=True),
    dict(name="coil fp16 baseline", kind="coil"),
    dict(name="coil vocab8192 ctx256 mbs32", kind="coil", vocab=8192, ctx=256, mbs=32),
    dict(name="coil vocab8192 ctx256 mbs32 compile", kind="coil", vocab=8192, ctx=256, mbs=32, compile_=True),
]:
    try:
        rows.append(run(**args))
    except Exception as e:  # keep going: one variant failing (e.g. compile) must not hide the others
        print(json.dumps({"name": args["name"], "error": repr(e)[:300]}), flush=True)
        torch.cuda.empty_cache()
json.dump(rows, open("bench_gpu.json", "w"), indent=1)
print("DONE", flush=True)
