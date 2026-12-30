"""Print result tables from a results folder.  python analyze.py results/r2_wikitext"""
import json, glob, os, sys

d = sys.argv[1] if len(sys.argv) > 1 else "results/r2_wikitext"
runs = {}
for f in sorted(glob.glob(os.path.join(d, "*.json"))):
    j = json.load(open(f))
    if "res" in j:
        runs[os.path.basename(f)[:-5]] = j
print(f"| run | params | val bpc | train s |\n| --- | --- | --- | --- |")
for k, r in sorted(runs.items(), key=lambda kv: kv[1]["res"]["bpc"]):
    print(f"| {k} | {r['params']:,} | {r['res']['bpc']:.4f} | {r['train_time']:.0f} |")
Rs = ["1", "2", "3", "4", "5", "6", "8", "12"]
print("\nDepth sweep (val bpc at R loops)\n| run | " + " | ".join("R=" + R for R in Rs) + " |")
for k, r in runs.items():
    ds = r["res"].get("depth_sweep")
    if ds:
        print(f"| {k} | " + " | ".join(f"{ds[R]['bpc']:.3f}" for R in Rs) + " |")
print("\nContraction: q_k = delta_{k+1}/delta_k at R=8")
for k, r in runs.items():
    ds = r["res"].get("depth_sweep")
    if ds:
        dl = ds["8"]["deltas"]
        print(k, [round(dl[i + 1] / dl[i], 2) for i in range(len(dl) - 1)])
print("\nConvergence exit at Rmax: eps -> (bpc, avg loops)")
for k, r in runs.items():
    e = r["res"].get("exit")
    if e:
        print(k, {eps: (round(v["bpc"], 3), round(v["avg_loops"], 2)) for eps, v in e.items()})
