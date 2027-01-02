import json
B = "results/r8_arena/coil_plus2_s{}.json"
N = "results/r13_neuromod/h1_neuromod_s{}.json"
res = {(t, s): json.load(open(p.format(s)))["res"] for t, p in (("b", B), ("n", N)) for s in (0, 1)}
rows = [("R=4 (학습 깊이)", lambda r: r["bpc"])]
for R in ["1", "2", "3", "5", "6", "8", "12"]:
    rows.append((f"고정 R={R}", lambda r, R=R: r["depth_sweep"][R]["bpc"]))
for e in ["0.1", "0.2", "0.3", "0.5", "0.7"]:
    rows.append((f"조기 종료 ε={e} bpc", lambda r, e=e: r["exit"][e]["bpc"]))
    rows.append((f"조기 종료 ε={e} 평균 루프", lambda r, e=e: r["exit"][e]["avg_loops"]))
print("| 지표 | 기준 s0 | 기준 s1 | 기준 평균 | B6 s0 | B6 s1 | B6 평균 | 차이 |")
print("| --- | --- | --- | --- | --- | --- | --- | --- |")
for name, f in rows:
    v = {k: f(r) for k, r in res.items()}
    mb, mn = (v[("b", 0)] + v[("b", 1)]) / 2, (v[("n", 0)] + v[("n", 1)]) / 2
    print(f"| {name} | {v[('b',0)]:.3f} | {v[('b',1)]:.3f} | {mb:.3f} | {v[('n',0)]:.3f} | {v[('n',1)]:.3f} | {mn:.3f} | {mn-mb:+.3f} |")
for t in "bn":
    for s in (0, 1):
        r = res[(t, s)]
        print(t, s, "deltas R4", [round(x, 3) for x in r["depth_sweep"]["4"]["deltas"]],
              "alpha", [round(x, 3) for x in r["alpha_mean_per_loop"]],
              "inj", [round(x, 3) for x in r["inject_gate_mean_per_loop"]])
for s in (0, 1):
    print("gain s", s, [[round(x, 3) for x in g] for g in res[("n", s)]["neuromod_gain_per_loop"]])
