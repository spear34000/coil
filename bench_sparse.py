"""CPU decode: what does sparse MLP firing (top-k units) buy for the down projection?

Batch-1 GEMV. Dense:  y = W_down @ a          (W_down: d x 4d, a: 4d)
Sparse: only the k active columns are read:  y = W_down[:, idx] @ a[idx]
With W stored transposed (4d x d, rows = units) the active rows are contiguous blocks, as a
sparse-aware kernel would lay them out.

  python bench_sparse.py --threads 2 --dims 512,1024,2048 --fracs 1.0,0.5,0.25,0.1
"""
import argparse, json, time
import torch

p = argparse.ArgumentParser()
p.add_argument("--threads", type=int, default=2)
p.add_argument("--dims", default="512,1024,2048")
p.add_argument("--fracs", default="1.0,0.5,0.25,0.1")
p.add_argument("--iters", type=int, default=300)
p.add_argument("--out", default="")
a = p.parse_args()
torch.set_num_threads(a.threads)
rows = []
for d in [int(x) for x in a.dims.split(",")]:
    WT = torch.randn(4 * d, d) * 0.02          # rows = MLP units
    act = torch.randn(4 * d)
    def timeit(fn):
        for _ in range(20): fn()
        t = time.perf_counter()
        for _ in range(a.iters): fn()
        return (time.perf_counter() - t) / a.iters * 1e6
    dense_us = timeit(lambda: act @ WT)
    for f in [float(x) for x in a.fracs.split(",")]:
        k = max(1, int(f * 4 * d))
        idx = torch.randperm(4 * d)[:k].sort().values
        av = act[idx]
        us = timeit(lambda: av @ WT.index_select(0, idx)) if f < 1 else dense_us
        rows.append(dict(d=d, active_frac=f, us=round(us, 1), speedup_vs_dense=round(dense_us / us, 2),
                         weight_MB_read=round(k * d * 4 / 2**20, 2)))
        print(rows[-1], flush=True)
if a.out:
    json.dump(rows, open(a.out, "w"), indent=1)
