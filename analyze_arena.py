"""Arena (r8) summary table from run jsons: mean over seeds, depth robustness, best exit.

  python analyze_arena.py results/r8_arena
"""
import glob, json, os, sys
from collections import defaultdict

d = sys.argv[1] if len(sys.argv) > 1 else "results/r8_arena"
groups = defaultdict(list)
for f in sorted(glob.glob(os.path.join(d, "*.json"))):
    j = json.load(open(f))
    if "args" not in j:
        continue
    groups[j["args"]["name"].rsplit("_s", 1)[0]].append(j)


def fmt(xs):
    xs = [x for x in xs if x is not None]
    return "/".join(f"{x:.3f}" for x in xs) if xs else "-"


print("| model | params | seeds | bpc @ trained R (each seed) | mean | R=1 | R=2 | R=3 | R=6 | R=12 | exit (bpc @ avg loops) |")
print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
rows = []
for name, js in groups.items():
    b = [j["res"]["bpc"] for j in js]
    mean = sum(b) / len(b)
    ds = lambda R: fmt([j["res"].get("depth_sweep", {}).get(str(R), {}).get("bpc") for j in js])
    # best exit: fewest loops with bpc within 0.005 of that seed's trained-depth bpc
    ex = []
    for j in js:
        r = j["res"]
        if r.get("avg_loops") and j["args"]["kind"] == "mor":
            ex.append(f'{r["bpc"]:.3f} @ {r["avg_loops"]:.2f} (router)')
            continue
        cands = [(v["avg_loops"], v["bpc"]) for v in r.get("exit", {}).values()
                 if v["avg_loops"] is not None and v["bpc"] <= r["bpc"] + 0.005]
        if cands:
            lo = min(cands)
            ex.append(f"{lo[1]:.3f} @ {lo[0]:.2f}")
    rows.append((mean, f'| {name} | {js[0]["params"]:,} | {len(js)} | {fmt(b)} | {mean:.4f} | {ds(1)} | {ds(2)} | '
                       f'{ds(3)} | {ds(6)} | {ds(12)} | {"; ".join(ex) or "-"} |'))
for _, r in sorted(rows):
    print(r)
