"""Draw the README figures from results/ as light and dark SVGs.

python assets/make_figures.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

THEMES = {
    "light": dict(text="#191919", muted="#666666", grid="#e6e6e6", axis="#bdbdbd",
                  box="#f6f8fa", boxline="#d0d7de", core="#e8f1fc",
                  s1="#257de0", s2="#f47230", s3="#00b894", s4="#f2a600"),
    "dark": dict(text="#efefef", muted="#9c9c9c", grid="#262c36", axis="#3d444d",
                 box="#161b22", boxline="#30363d", core="#10243d",
                 s1="#338ced", s2="#e76624", s3="#00a888", s4="#d28e05"),
}
FONT = "font-family:-apple-system,BlinkMacSystemFont,'Segoe UI','Apple SD Gothic Neo','Noto Sans KR',Helvetica,Arial,sans-serif"


def svg(w, h, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'style="{FONT}">{body}</svg>\n')


def text(x, y, s, fill, size=13, anchor="start", weight=400):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{s}</text>')


def log_curve(path):
    pts = []
    for line in open(os.path.join(ROOT, path)):
        r = json.loads(line)
        if "val_loss" in r:
            pts.append((r["tokens"] / 1e6, r["val_loss"]))
    return pts


# ---------------------------------------------------------------- architecture
def architecture(t):
    W, H = 880, 250
    b = []
    b.append('<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
             f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{t["muted"]}"/></marker></defs>')

    def box(x, y, w, h, title, sub, fill, line, tcol):
        b.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" stroke="{line}" stroke-width="1.5"/>')
        b.append(text(x + w / 2, y + h / 2 - 3, title, tcol, 15, "middle", 600))
        b.append(text(x + w / 2, y + h / 2 + 17, sub, t["muted"], 12, "middle"))

    def arrow(x1, y1, x2, y2, dash=False):
        d = ' stroke-dasharray="4 4"' if dash else ""
        b.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{t["muted"]}" stroke-width="1.5"{d} marker-end="url(#a)"/>')

    y, h = 92, 72
    box(20, y, 110, h, "토큰", "임베딩", t["box"], t["boxline"], t["text"])
    box(170, y, 130, h, "Prelude", "고유 층 2개", t["box"], t["boxline"], t["text"])
    box(350, y - 10, 200, h + 20, "Core", "공유 블록 4층 × R회", t["core"], t["s1"], t["s1"])
    box(600, y, 120, h, "Coda", "고유 층 2개", t["box"], t["boxline"], t["text"])
    box(760, y, 100, h, "LM head", "다음 토큰", t["box"], t["boxline"], t["text"])
    cy = y + h / 2
    arrow(130, cy, 168, cy)
    arrow(300, cy, 348, cy)
    arrow(550, cy, 598, cy)
    arrow(720, cy, 758, cy)
    # loop arrow over the core
    b.append(f'<path d="M520,{y - 10} C520,{y - 58} 380,{y - 58} 380,{y - 12}" fill="none" stroke="{t["s1"]}" '
             f'stroke-width="2" marker-end="url(#a)"/>')
    b.append(text(450, y - 50, "같은 가중치로 반복 · L3 캐시 상주", t["s1"], 12.5, "middle", 600))
    # input injection from prelude
    b.append(f'<path d="M235,{y + h} C235,{y + h + 46} 400,{y + h + 46} 400,{y + h + 12}" fill="none" '
             f'stroke="{t["muted"]}" stroke-width="1.5" stroke-dasharray="4 4" marker-end="url(#a)"/>')
    b.append(text(318, y + h + 56, "매 루프 입력 재주입 (학습 게이트)", t["muted"], 12, "middle"))
    # exit
    b.append(f'<path d="M500,{y + h + 10} C500,{y + h + 46} 640,{y + h + 46} 650,{y + h + 2}" fill="none" '
             f'stroke="{t["muted"]}" stroke-width="1.5" marker-end="url(#a)"/>')
    b.append(text(585, y + h + 56, "토큰별 δ &lt; ε이면 조기 종료", t["muted"], 12, "middle"))
    return svg(W, H, "".join(b))


# ---------------------------------------------------------------- line chart
def line_chart(t, series, xr, yr, xticks, yticks, xfmt, xlabel, ylabel, ref=None, W=720, H=380, show_val=True,
               clip=False):
    """clip=True: lines leaving the y-range are cut at the plot edge; their end label sits at the edge."""
    L, R, T, B = 64, 150, 24, 52
    pw, ph = W - L - R, H - T - B
    sx = lambda x: L + (x - xr[0]) / (xr[1] - xr[0]) * pw
    sy = lambda y: T + (yr[1] - y) / (yr[1] - yr[0]) * ph
    b = []
    for v in yticks:
        b.append(f'<line x1="{L}" y1="{sy(v):.1f}" x2="{L + pw}" y2="{sy(v):.1f}" stroke="{t["grid"]}" stroke-width="1"/>')
        b.append(text(L - 8, sy(v) + 4, f"{v:.2f}", t["muted"], 12, "end"))
    b.append(f'<line x1="{L}" y1="{T + ph}" x2="{L + pw}" y2="{T + ph}" stroke="{t["axis"]}" stroke-width="1"/>')
    for v in xticks:
        b.append(text(sx(v), T + ph + 20, xfmt(v), t["muted"], 12, "middle"))
    b.append(text(L + pw / 2, H - 8, xlabel, t["muted"], 12.5, "middle"))
    b.append(text(14, T + ph / 2, ylabel, t["muted"], 12.5, "middle").replace(
        "<text ", f'<text transform="rotate(-90 14 {T + ph / 2})" '))
    if ref:
        rv, rl = ref
        b.append(f'<line x1="{L}" y1="{sy(rv):.1f}" x2="{L + pw}" y2="{sy(rv):.1f}" stroke="{t["muted"]}" '
                 f'stroke-width="1.5" stroke-dasharray="5 5"/>')
        b.append(text(L + pw + 10, sy(rv) + 4, rl, t["muted"], 12.5))
    labels = []
    if clip:
        b.append(f'<defs><clipPath id="plot"><rect x="{L - 6}" y="{T - 6}" width="{pw + 12}" height="{ph + 12}"/></clipPath></defs>')
    for name, color, pts, dash in series:
        pts = [(x, y) for x, y in pts if xr[0] <= x <= xr[1]]
        d = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for i, (x, y) in enumerate(pts))
        da = ' stroke-dasharray="6 4"' if dash else ""
        cp = ' clip-path="url(#plot)"' if clip else ""
        if clip:
            b.append(f'<g{cp}>')
        b.append(f'<path d="{d}" fill="none" stroke="{t[color]}" stroke-width="2.25" stroke-linejoin="round" '
                 f'stroke-linecap="round"{da}/>')
        for x, y in pts:
            b.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3.5" fill="{t[color]}"/>')
        if clip:
            b.append('</g>')
        labels.append([min(max(sy(pts[-1][1]), T), T + ph), name, color, pts[-1][1]])
    labels.sort()
    for i in range(1, len(labels)):  # keep end labels 18px apart
        labels[i][0] = max(labels[i][0], labels[i - 1][0] + 18)
    for y, name, color, v in labels:
        b.append(f'<rect x="{L + pw + 10}" y="{y - 6:.1f}" width="10" height="3" rx="1.5" fill="{t[color]}"/>')
        b.append(text(L + pw + 26, y, (f'{name} <tspan fill="{t["muted"]}">{v:.3f}</tspan>' if show_val else name), t["text"], 12.5)
                 .replace(f'y="{y:.1f}"', f'y="{y + 4:.1f}"'))
    return svg(W, H, "".join(b))


def gpu_curves(t):
    s = [
        ("Coil", "s1", log_curve("results/r6_fineweb_300m_muon/coil_best_muon/log.jsonl"), False),
        ("dense 8층", "s2", log_curve("results/r6_fineweb_300m_muon/dense8_muon/log.jsonl"), False),
        ("dense 12층", "s3", log_curve("results/r7_fineweb_300m_muon_k5/dense12_muon/log.jsonl"), False),
    ]
    return line_chart(t, s, (150, 302), (3.72, 4.12), [150, 200, 250, 300], [3.75, 3.85, 3.95, 4.05],
                      lambda v: f"{v:.0f}M", "학습 토큰", "검증 손실 (nat, 학습 중 평가)", show_val=False)


def depth_flex(t):
    def sweep(f, key):
        d = json.load(open(os.path.join(ROOT, "results/r4_cpu_d256", f)))
        ds = d["res"][key]
        return [(int(k), v["bpc"]) for k, v in sorted(ds.items(), key=lambda kv: int(kv[0])) if int(k) in (1, 2, 3, 4, 5, 6, 8, 12)]
    coil = sweep("d256_coil_best.json", "depth_sweep")
    loop = sweep("d256_loop.json", "depth_sweep")
    d3 = json.load(open(os.path.join(ROOT, "results/r4_cpu_d256/d256_dense3.json")))
    d3v = d3["res"]["bpc"]
    s = [("Coil", "s1", coil, False), ("기본 루프", "s4", loop, False)]
    return line_chart(t, s, (1, 12), (1.93, 2.50), [1, 2, 4, 6, 8, 12], [1.95, 2.10, 2.25, 2.40],
                      lambda v: f"R={v:.0f}", "추론 시 루프 수 (학습은 R=4 근처)", "검증 bpc",
                      ref=(d3v, f"dense 3층 {d3v:.3f}"))


def arena_depth(t):
    """r8 arena: mean bpc over seeds at each inference depth R (MoR: R = max recursions, router picks fewer)."""
    import glob
    def mean_sweep(prefix):
        runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(ROOT, "results/r8_arena", prefix + "_s*.json")))]
        Rs = [1, 2, 3, 4, 5, 6, 8, 12]
        return [(R, sum(r["res"]["depth_sweep"][str(R)]["bpc"] for r in runs) / len(runs)) for R in Rs]
    d3 = [json.load(open(f))["res"]["bpc"] for f in sorted(glob.glob(os.path.join(ROOT, "results/r8_arena/dense3_s*.json")))]
    d3v = sum(d3) / len(d3)
    s = [("Coil+", "s1", mean_sweep(ARENA_COIL), False), ("RRT", "s2", mean_sweep("rrt"), False),
         ("Ouro", "s3", mean_sweep("ouro"), False), ("MoR", "s4", mean_sweep("mor"), False)]
    return line_chart(t, s, (1, 12), (1.93, 2.30), [1, 2, 3, 4, 6, 8, 12], [1.95, 2.05, 2.15, 2.25],
                      lambda v: f"R={v:.0f}", "추론 시 루프 수 (모두 R=4 근처로 학습, 2시드 평균)", "검증 bpc",
                      ref=(d3v, f"dense 3층 {d3v:.3f}"), clip=True)


ARENA_COIL = "coil_plus2"

if __name__ == "__main__":
    for name, fn in [("architecture", architecture), ("gpu_curves", gpu_curves), ("depth_flex", depth_flex),
                     ("arena_depth", arena_depth)]:
        for th, t in THEMES.items():
            p = os.path.join(HERE, f"{name}-{th}.svg")
            open(p, "w").write(fn(t))
            print(p)
