"""Arena CPU latency: rebuild each trained run from its json args, load the .pt, time a batch-1 full-sequence
forward (ctx 128, prefill-like) on ONE thread with nothing else running. Run after training has finished.

  python arena_bench.py runs_arena --out results/r8_arena/latency.json

Reports median ms over --reps at the trained depth, plus block passes per token (compute proxy):
dense = n_layers; looped = n_pre + n_post + loops (avg loops for MoR routing / exit settings from the run json).
"""
import argparse, glob, json, os, statistics, time
import torch
from coil.model import LM

p = argparse.ArgumentParser()
p.add_argument("runs")
p.add_argument("--out", default="results/r8_arena/latency.json")
p.add_argument("--reps", type=int, default=50)
a = p.parse_args()
torch.set_num_threads(1)

out = {}
for jf in sorted(glob.glob(os.path.join(a.runs, "*.json"))):
    pt = jf[:-5] + ".pt"
    if not os.path.exists(pt):
        continue
    j = json.load(open(jf)); g = j["args"]
    kw = dict(d=g["d"], ctx=g["ctx"], kind=g["kind"], n_layers=g["n_layers"], R=g["R"],
              n_pre=g.get("n_pre", 1), n_core=g.get("n_core", 1), n_post=g.get("n_post", 1), Rmin=g["Rmin"],
              Rmax=g["Rmax"], kv_share=bool(g["kv_share"]), damp=bool(g["damp"]), modulate=bool(g["modulate"]),
              inject=g["inject"], inject_init=g.get("inject_init", 0.0), mlp_act=g.get("mlp_act", "gelu"),
              lora_rank=g.get("lora_rank", 4), coil_lora=bool(g.get("coil_lora", 0)))
    m = LM(256, **kw); m.load_state_dict(torch.load(pt, map_location="cpu")); m.eval()
    x = torch.randint(0, 256, (1, g["ctx"]))
    with torch.no_grad():
        for _ in range(5):
            m(x)
        ts = []
        for _ in range(a.reps):
            t = time.perf_counter(); m(x); ts.append(time.perf_counter() - t)
    if g["kind"] == "dense":
        passes = g["n_layers"]
    else:
        loops = j["res"].get("avg_loops") or g["R"]
        passes = 2 + loops
    out[j["args"]["name"]] = {"kind": g["kind"], "params": j["params"], "bpc": j["res"]["bpc"],
                              "ms_b1_ctx128": 1000 * statistics.median(ts), "block_passes": passes}
    print(f'{j["args"]["name"]:16s} {g["kind"]:7s} params {j["params"]:>8d} bpc {j["res"]["bpc"]:.4f} '
          f'ms {out[j["args"]["name"]]["ms_b1_ctx128"]:.2f} passes {passes:.2f}', flush=True)
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump(out, open(a.out, "w"), indent=1)
