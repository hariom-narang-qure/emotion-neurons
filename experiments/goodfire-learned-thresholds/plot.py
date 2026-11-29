"""The frontier of active share against KL: fixed percentile bands against learned ones. CPU, seconds.

    python experiments/goodfire-learned-thresholds/plot.py

- Reads `ablation.json` of every scored run in this folder (`baseline_*`, `ablation_*`). One panel per depth k:
  layers k to 31 ablated, for k = 24, 16, 8 and 0.
- Active share: the cells left as they are, 1 - the ablated fraction. Lower is sparser.
- Baselines: one percentile band each (p10/p90 to p1/p99), joined by a line in order of active share.
- Learned bands: one point per training run. The uniform control: the learned offsets' per-layer median for every neuron.
- KL is on a log scale: the points span a factor of ten.
- The k = 0 panel also marks Goodfire's own p5/p95 point (Qwen3.6-35B-A3B, routed MoE neurons only), as reported in
  `goodfire-attention-sink`. It is another model, so it is a reference, not a baseline.
- Writes report.html next to this script, with a table of every point.
"""

import json
import math
import re
from pathlib import Path

HERE = Path(__file__).parent
WIDTH, HEIGHT = 720, 380
LEFT, RIGHT, TOP, BOTTOM = 56, 200, 16, 44
KL_TICKS = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]
DEPTHS = [24, 16, 8, 0]
GOODFIRE_P5_P95 = {"Goodfire p5/p95, Qwen3.6-35B-A3B": {"active": 1 - 0.888, "kl": 0.162, "loss_change": 0.091}}


def band_result(run: Path) -> dict:
    ablations = json.loads((run / "ablation.json").read_text())["ablations"]
    band = next(a for a in ablations if a["name"].startswith("band"))
    return {"active": 1 - band["ablated_fraction"], "kl": band["kl_per_position"], "loss_change": band["loss_change"]}


def label_of(run: str) -> str:
    """baseline_k24_p3 -> p3/p97; ablation_k24_lambda2_eps0p02 -> lambda 2, eps 0.02."""
    baseline = re.fullmatch(r"baseline_k[0-9]+_p([0-9]+)", run)
    if baseline:
        low = int(baseline.group(1))
        return f"p{low}/p{100 - low}"
    if run.startswith("ablation_uniform"):
        return "uniform offsets (lambda 2)"
    match = re.fullmatch(r"ablation_k[0-9]+_lambda([0-9p]+)(?:_eps([0-9p]+))?(?:_lr([0-9p]+))?(?:_epochs([0-9]+))?", run)
    assert match, f"unexpected run name {run}"
    lam, eps, lr, epochs = (None if v is None else v.replace("p", ".") for v in match.groups())  # 0p5 -> 0.5
    extras = [f"eps {eps}"] * (eps is not None) + [f"lr {lr}"] * (lr is not None) + [f"{epochs} epochs"] * (epochs is not None)
    return ", ".join([f"lambda {lam}", *extras])


def points(prefix: str) -> dict[str, dict]:
    runs = sorted(p for p in HERE.glob(f"{prefix}*") if (p / "ablation.json").exists())
    return {label_of(p.name): band_result(p) for p in runs}


def ticks_covering(values: list[float]) -> list[float]:
    """The KL ticks from the last one at or below the smallest value to the first one at or above the largest."""
    lo = max(t for t in KL_TICKS if t <= min(values))
    hi = min(t for t in KL_TICKS if t >= max(values))
    return [t for t in KL_TICKS if lo <= t <= hi]


class Axes:
    def __init__(self, active_max: float, ticks: list[float]):
        self.active_max = active_max
        self.ticks = ticks
        self.log_lo, self.log_hi = math.log10(ticks[0]), math.log10(ticks[-1])

    def x(self, active: float) -> float:
        return LEFT + active / self.active_max * (WIDTH - LEFT - RIGHT)

    def y(self, kl: float) -> float:
        return TOP + (self.log_hi - math.log10(kl)) / (self.log_hi - self.log_lo) * (HEIGHT - TOP - BOTTOM)


def grid(ax: Axes) -> str:
    rows = "".join(
        f'<line class="grid" x1="{LEFT}" x2="{WIDTH - RIGHT}" y1="{ax.y(v):.1f}" y2="{ax.y(v):.1f}"/>'
        f'<text class="tick" x="{LEFT - 8}" y="{ax.y(v) + 4:.1f}" text-anchor="end">{v:g}</text>'
        for v in ax.ticks
    )
    steps = [i * 0.05 for i in range(int(ax.active_max / 0.05) + 1)]
    cols = "".join(
        f'<text class="tick" x="{ax.x(v):.1f}" y="{HEIGHT - BOTTOM + 18}" text-anchor="middle">{v:.2f}</text>' for v in steps
    )
    return rows + cols


def labeled(name: str) -> bool:
    """The eps, lr and epoch runs sit on the lambda curve and their labels would collide; the table and the tooltips name them."""
    return "eps" not in name and "lr" not in name and "epochs" not in name


def label(name: str, x: float, y: float, below: bool) -> str:
    """Above right of the point, or below left: Goodfire's point sits on a learned one, so its label goes elsewhere."""
    if below:
        return f'<text class="direct" x="{x - 10:.1f}" y="{y + 20:.1f}" text-anchor="end">{name}</text>'
    return f'<text class="direct" x="{x + 8:.1f}" y="{y - 7:.1f}">{name}</text>'


def marks(cls: str, pts: dict[str, dict], ax: Axes, joined: bool) -> str:
    ordered = sorted(pts.items(), key=lambda kv: kv[1]["active"])
    line = ""
    if joined:
        coords = " ".join(f"{ax.x(p['active']):.1f},{ax.y(p['kl']):.1f}" for _, p in ordered)
        line = f'<polyline class="line {cls}" points="{coords}"/>'
    dots = "".join(
        f'<circle class="dot {cls}" cx="{ax.x(p["active"]):.1f}" cy="{ax.y(p["kl"]):.1f}" r="{9 if cls == "goodfire" else 5}">'
        f"<title>{name}: active {p['active']:.3f}, KL {p['kl']:.3f}, loss change {p['loss_change']:+.3f}</title></circle>"
        + (label(name, ax.x(p["active"]), ax.y(p["kl"]), below=cls == "goodfire") if labeled(name) else "")
        for name, p in ordered
    )
    return line + dots


def table(panels: dict[int, dict[str, dict[str, dict]]]) -> str:
    rows = "".join(
        f"<tr><td>{k} to 31</td><td>{group}</td><td>{name}</td><td>{p['active']:.3f}</td><td>{p['kl']:.3f}</td><td>{p['loss_change']:+.3f}</td></tr>"
        for k, groups in panels.items()
        for group, pts in groups.items()
        for name, p in sorted(pts.items(), key=lambda kv: kv[1]["active"])
    )
    return (
        '<details open><summary>Values as a table</summary><div class="scroll"><table>'
        "<tr><th>layers</th><th>kind</th><th>band</th><th>active share</th><th>KL per position</th><th>loss change</th></tr>"
        f"{rows}</table></div></details>"
    )


STYLE = """
.viz-root { color-scheme: light; --surface-1: #fcfcfb; --text-primary: #0b0b0b; --text-secondary: #52514e;
  --muted: #8a8984; --rule: #e3e2de; --series-1: #f47230; --series-2: #257de0; --series-3: #6a4ce2; }
@media (prefers-color-scheme: dark) { .viz-root { color-scheme: dark; --surface-1: #191919; --text-primary: #efefef;
  --text-secondary: #c3c2b7; --muted: #9c9c9c; --rule: #34332f; --series-1: #e76624; --series-2: #338ced; --series-3: #9887ef; } }
body { margin: 0; }
.viz-root { background: var(--surface-1); color: var(--text-primary); font: 14px/1.4 system-ui, sans-serif; padding: 24px 16px; min-height: 100vh; }
h1 { font-size: 18px; margin: 0 0 4px; }
.sub { color: var(--text-secondary); margin: 0 0 12px; max-width: 760px; }
.legend { display: flex; flex-wrap: wrap; gap: 16px; color: var(--text-secondary); font-size: 13px; margin-bottom: 8px; }
.legend i { display: inline-block; width: 10px; height: 10px; border-radius: 50%; vertical-align: middle; margin-right: 6px; }
figure { margin: 0; max-width: 900px; }
svg { width: 100%; height: auto; display: block; }
.grid { stroke: var(--rule); stroke-width: 1; }
.tick, .axis { fill: var(--muted); font-size: 11px; }
.line { fill: none; stroke-width: 2; }
.line.baseline { stroke: var(--series-1); }
.dot { stroke: var(--surface-1); stroke-width: 2; }
.dot.baseline { fill: var(--series-1); } .dot.learned { fill: var(--series-2); } .dot.uniform { fill: var(--series-3); }
.dot.goodfire { fill: none; stroke: var(--text-primary); stroke-width: 2; }
.legend i.goodfire { background: var(--surface-1) !important; border: 2px solid var(--text-primary); box-sizing: border-box; }
.panel-title { font-weight: 600; margin: 20px 0 4px; }
.direct { font-size: 11px; fill: var(--text-secondary); }
details { margin-top: 24px; color: var(--text-secondary); }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; font-variant-numeric: tabular-nums; font-size: 12px; color: var(--text-primary); }
th, td { padding: 3px 8px; border-bottom: 1px solid var(--rule); text-align: right; }
th { color: var(--text-secondary); font-weight: 600; }
"""


def depth_groups(k: int) -> dict[str, dict[str, dict]]:
    groups = {"percentile band": points(f"baseline_k{k}_p"), "learned band": points(f"ablation_k{k}_lambda")}
    if k == 24:
        groups["uniform control"] = points("ablation_uniform")
    if k == 0:
        groups["Goodfire (another model)"] = GOODFIRE_P5_P95
    return groups


def panel(k: int, groups: dict[str, dict[str, dict]]) -> str:
    every = [p for pts in groups.values() for p in pts.values()]
    ax = Axes(0.05 * math.ceil(max(p["active"] for p in every) / 0.05), ticks_covering([p["kl"] for p in every]))
    classes = {
        "percentile band": "baseline",
        "uniform control": "uniform",
        "Goodfire (another model)": "goodfire",
        "learned band": "learned",
    }
    svg = grid(ax) + "".join(marks(classes[g], pts, ax, joined=g == "percentile band") for g, pts in groups.items())
    middle = (TOP + HEIGHT - BOTTOM) / 2
    return f"""<p class="panel-title">Layers {k} to 31 ablated</p>
<figure><svg viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-label="KL per position against active share, layers {k} to 31">
{svg}
<text class="axis" x="{(LEFT + WIDTH - RIGHT) / 2}" y="{HEIGHT - 6}" text-anchor="middle">active share: cells left as they are</text>
<text class="axis" x="14" y="{middle}" text-anchor="middle" transform="rotate(-90 14 {middle})">KL per position (log scale)</text>
</svg></figure>"""


def legend() -> str:
    items = [
        ("var(--series-1)", "", "percentile band"),
        ("var(--series-2)", "", "learned band"),
        ("var(--series-3)", "", "uniform control (k = 24)"),
    ]
    items.append(("", "goodfire", "Goodfire p5/p95 on Qwen3.6-35B-A3B (k = 0)"))
    return "".join(f'<span><i class="{cls}" style="background:{color}"></i>{name}</span>' for color, cls, name in items)


def main():
    panels = {k: depth_groups(k) for k in DEPTHS}
    title = "Band ablation of Qwen-1 7B Chat: learned thresholds against percentile bands"
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Learned band frontier</title><style>{STYLE}</style></head>
<body><main class="viz-root">
<h1>{title}</h1>
<p class="sub">Each MLP neuron of layers k to 31 is set to its median wherever its value lies inside its band. Scored on held-out text (105k tokens).
Lower left is better: fewer cells left active, and less change to the next-token distribution.
At k = 24, the unlabeled blue points are lambda 2 with another eps (0.02, 0.1), lr (0.003, 0.03) or 3 epochs. Hover a point for its values.</p>
<div class="legend">{legend()}</div>
{"".join(panel(k, groups) for k, groups in panels.items())}
{table(panels)}
</main></body></html>"""
    (HERE / "report.html").write_text(page)
    print(f"[saved] {HERE / 'report.html'}")


if __name__ == "__main__":
    main()
