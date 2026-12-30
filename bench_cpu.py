"""Decode-step microbenchmark: does a looped (weight-reused) layer cost less per pass on CPU than a fresh layer?
Random weights, batch 1, KV cache of `ctx` tokens, fp32. Same FLOPs for dense vs looped at equal effective depth.
Usage: python bench_cpu.py --threads 2
"""
import argparse, time, json, torch, torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--threads", type=int, default=2)
p.add_argument("--dims", default="512,1024,2048")
p.add_argument("--depth", type=int, default=12)
p.add_argument("--ctx", type=int, default=256)
p.add_argument("--tokens", type=int, default=20)
p.add_argument("--out", default="bench.json")
a = p.parse_args()
torch.set_num_threads(a.threads)


def make_layer(d):
    return dict(qkv=torch.randn(3 * d, d) * 0.02, o=torch.randn(d, d) * 0.02,
                up=torch.randn(4 * d, d) * 0.02, down=torch.randn(d, 4 * d) * 0.02)


def step(L, x, K, V, nh=16):
    d = x.shape[0]; hd = d // nh
    q, k, v = torch.mv(L["qkv"], x).split(d)
    q = q.view(nh, 1, hd)
    att = torch.softmax((q @ K.transpose(1, 2)) / hd ** 0.5, -1) @ V  # (nh,1,hd)
    x = x + torch.mv(L["o"], att.reshape(d))
    x = x + torch.mv(L["down"], F.gelu(torch.mv(L["up"], x)))
    return x


res = []
for d in [int(s) for s in a.dims.split(",")]:
    nh = 16
    layer_mb = 12 * d * d * 4 / 2**20
    configs = {"dense": (a.depth, 1)}
    for m in [1, 2, 3, 4, 6]:
        if a.depth % m == 0 and m < a.depth:
            configs[f"loop{m}x{a.depth // m}"] = (m, a.depth // m)
    for name, (m, r) in configs.items():
        layers = [make_layer(d) for _ in range(m)]
        # one KV cache per *logical* layer (worst case: per-loop KV)
        K = [torch.randn(nh, a.ctx, d // nh) for _ in range(a.depth)]
        V = [torch.randn(nh, a.ctx, d // nh) for _ in range(a.depth)]
        x = torch.randn(d)
        pass_t = [0.0] * r

        def token():
            global x
            h = x
            li = 0
            for rr in range(r):
                t0 = time.perf_counter()
                for L in layers:
                    h = step(L, h, K[li], V[li], nh); li += 1
                pass_t[rr] += time.perf_counter() - t0
            return h

        for _ in range(3): token()
        pass_t = [0.0] * r
        t0 = time.perf_counter()
        for _ in range(a.tokens): token()
        ms = (time.perf_counter() - t0) / a.tokens * 1000
        per_pass = [t / a.tokens * 1000 for t in pass_t]
        row = dict(d=d, config=name, unique_layers=m, loops=r, unique_MB=round(m * layer_mb, 1),
                   ms_per_token=round(ms, 3), tok_s=round(1000 / ms, 2),
                   first_pass_ms=round(per_pass[0], 3),
                   later_pass_ms=round(sum(per_pass[1:]) / max(1, r - 1), 3) if r > 1 else None)
        print(row, flush=True)
        res.append(row)
        del layers, K, V
json.dump(res, open(a.out, "w"), indent=1)
