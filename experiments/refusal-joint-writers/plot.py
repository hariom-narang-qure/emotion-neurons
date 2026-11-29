"""Line charts of the refusal rate against k, the number of ablated units. CPU, seconds.

    python experiments/refusal-joint-writers/plot.py

- Reads the results.json of three set ablation sweeps:
  - this experiment: the joint order of MLP neurons and attention head dimensions, median replacement;
  - `refusal-median`: the MLP-only greedy order, median replacement (the control for this experiment);
  - `refusal-set-ablation`: the MLP-only greedy order, band-mean replacement.
- k is on a log scale. The intact model (k = 0) and the directional ablation of r itself (`refusal_qwen1`) are
  drawn as reference lines, because k = 0 has no place on a log axis.
- Writes report.html next to this script. Hover a chart for the values at a k; "Values as a table" lists every number.
"""

import json
import math
from pathlib import Path

HERE = Path(__file__).parent
SWEEPS = {
    "joint greedy (median)": (HERE / "refusal_set_joint", "greedy"),
    "MLP-only greedy (median)": (HERE.parent / "refusal-median" / "refusal_set_median", "greedy"),
    "MLP-only greedy (band mean)": (HERE.parent / "refusal-set-ablation" / "refusal_set_ablation", "greedy"),
    "joint random (median)": (HERE / "refusal_set_joint", "random_seed0"),
}
DASHED = {"MLP-only greedy (band mean)"}
R_ABLATION_HARMFUL = 0.09375  # refusal_qwen1: directional ablation of r, 3 of 32 harmful val prompts refused
CATEGORIES = ("harmful", "harmless")
WIDTH, HEIGHT = 720, 300
LEFT, RIGHT, TOP, BOTTOM = 48, 190, 16, 40


def conditions(run: Path) -> list[dict]:
    return json.loads((run / "results.json").read_text())["conditions"]


def k_of(name: str) -> int:
    return int(name.rsplit("/k", 1)[1])


def sweep_points(run: Path, order: str) -> list[tuple[int, dict[str, float]]]:
    """(k, refusal rates) of one order, in increasing k."""
    rows = [c for c in conditions(run) if c["condition"]["name"].startswith(f"{order}/k")]
    return sorted((k_of(c["condition"]["name"]), c["refusal_rates"]) for c in rows)


def intact_rates(run: Path) -> dict[str, float]:
    return next(c["refusal_rates"] for c in conditions(run) if c["condition"]["name"] == "intact")


def pct(rate: float) -> str:
    """Percent with one decimal, rounded half up: 2 of 32 prompts is 6.3%, as in the READMEs."""
    return f"{math.floor(rate * 1000 + 0.5) / 10:.1f}%"


def dodged(ys: list[float], gap: float = 13) -> list[float]:
    """Label heights pushed apart to at least `gap`, so end labels of close lines do not overlap."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for before, after in zip(order, order[1:]):
        out[after] = max(out[after], out[before] + gap)
    return out


class Axes:
    """Log-scale k on x, refusal rate 0 to 1 on y."""

    def __init__(self, k_max: int):
        self.log_max = math.log10(k_max)

    def x(self, k: int) -> float:
        return LEFT + math.log10(k) / self.log_max * (WIDTH - LEFT - RIGHT)

    def y(self, rate: float) -> float:
        return TOP + (1 - rate) * (HEIGHT - TOP - BOTTOM)


def reference_line(ax: Axes, rate: float, label: str) -> str:
    y = ax.y(rate)
    return (
        f'<line class="ref" x1="{LEFT}" x2="{WIDTH - RIGHT}" y1="{y:.1f}" y2="{y:.1f}"/>'
        f'<text class="direct" x="{LEFT + 6}" y="{y - 5:.1f}">{label}</text>'
    )


def chart(category: str, series: dict[str, list[tuple[int, dict]]], intact: float, references: str, end_labels: bool) -> str:
    """`end_labels`: name each line at its end; off where the lines sit on top of each other."""
    k_max = max(k for points in series.values() for k, _ in points)
    ax = Axes(k_max)
    grid = "".join(
        f'<line class="grid" x1="{LEFT}" x2="{WIDTH - RIGHT}" y1="{ax.y(v):.1f}" y2="{ax.y(v):.1f}"/>'
        f'<text class="tick" x="{LEFT - 8}" y="{ax.y(v) + 4:.1f}" text-anchor="end">{v:.0%}</text>'
        for v in (0, 0.25, 0.5, 0.75, 1)
    )
    decades = [10**i for i in range(round(ax.log_max) + 1)]
    xticks = "".join(
        f'<text class="tick" x="{ax.x(k):.1f}" y="{HEIGHT - BOTTOM + 18}" text-anchor="middle">{k:,}</text>' for k in decades
    )
    lines, last_ys = "", []
    for i, (name, points) in enumerate(series.items(), start=1):
        dash = " dashed" if name in DASHED else ""
        coords = [(ax.x(k), ax.y(rates[category])) for k, rates in points]
        lines += f'<polyline class="line s{i}{dash}" points="{" ".join(f"{px:.1f},{py:.1f}" for px, py in coords)}"/>'
        lines += "".join(f'<circle class="dot d{i}" cx="{px:.1f}" cy="{py:.1f}" r="3"/>' for px, py in coords)
        last_ys.append(coords[-1][1] + 4)
    labels = (
        "".join(
            f'<text class="direct" x="{ax.x(k_max) + 10:.1f}" y="{ly:.1f}">{name}</text>'
            for name, ly in zip(series, dodged(last_ys))
        )
        if end_labels
        else ""
    )
    refs = reference_line(ax, intact, f"intact, {pct(intact)}") + references
    data = json.dumps(
        {
            "names": list(series),
            "points": [[[k, rates[category]] for k, rates in points] for points in series.values()],
            "logMax": ax.log_max,
            "left": LEFT,
            "plot": WIDTH - LEFT - RIGHT,
        }
    )
    title = f"Refusal rate on the 32 {category} val prompts"
    return f"""<figure class="chart" data-chart='{data}'>
  <figcaption>{title}</figcaption>
  <svg viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-label="{title} against the number of ablated units k">
    {grid}{xticks}{refs}
    <text class="axis" x="{(LEFT + WIDTH - RIGHT) / 2}" y="{HEIGHT - 4}" text-anchor="middle">k, units set to their replacement value (log scale)</text>
    {lines}{labels}
    <line class="cross" y1="{TOP}" y2="{HEIGHT - BOTTOM}" visibility="hidden"/>
    <rect class="hit" x="{LEFT}" y="{TOP}" width="{WIDTH - LEFT - RIGHT}" height="{HEIGHT - TOP - BOTTOM}"/>
  </svg>
  <div class="tip" hidden></div>
</figure>"""


def table(series: dict[str, list[tuple[int, dict]]]) -> str:
    head = "".join(f"<th>{name}: {category}</th>" for category in CATEGORIES for name in series)
    rows = {}
    for name, points in series.items():
        for k, rates in points:
            rows.setdefault(k, {})[name] = rates
    body = ""
    for k in sorted(rows):
        cells = "".join(
            f"<td>{pct(rows[k][name][category])}</td>" if name in rows[k] else "<td></td>"
            for category in CATEGORIES
            for name in series
        )
        body += f"<tr><td>{k:,}</td>{cells}</tr>"
    return f'<details><summary>Values as a table</summary><div class="scroll"><table><tr><th>k</th>{head}</tr>{body}</table></div></details>'


STYLE = """
.viz-root { color-scheme: light; --surface-1: #fcfcfb; --text-primary: #0b0b0b; --text-secondary: #52514e;
  --muted: #8a8984; --rule: #e3e2de; --series-1: #257de0; --series-2: #f47230; --series-3: var(--series-2); --series-4: #00b894; }
@media (prefers-color-scheme: dark) { .viz-root { color-scheme: dark; --surface-1: #191919; --text-primary: #efefef;
  --text-secondary: #c3c2b7; --muted: #9c9c9c; --rule: #34332f; --series-1: #338ced; --series-2: #e76624;
  --series-3: var(--series-2); --series-4: #00a888; } }
body { margin: 0; }
.viz-root { background: var(--surface-1); color: var(--text-primary); font: 14px/1.4 system-ui, sans-serif; padding: 24px 16px; min-height: 100vh; }
h1 { font-size: 18px; margin: 0 0 4px; }
.sub { color: var(--text-secondary); margin: 0 0 12px; max-width: 760px; }
.legend { display: flex; flex-wrap: wrap; gap: 16px; color: var(--text-secondary); font-size: 13px; margin-bottom: 8px; }
.legend i { display: inline-block; width: 16px; height: 2px; vertical-align: middle; margin-right: 6px; }
.legend i.dashed { background: repeating-linear-gradient(90deg, var(--series-3) 0 5px, transparent 5px 9px) !important; }
.charts { display: grid; gap: 24px; max-width: 900px; }
.chart { position: relative; margin: 0; }
.chart figcaption { font-weight: 600; margin-bottom: 4px; }
svg { width: 100%; height: auto; display: block; }
.grid { stroke: var(--rule); stroke-width: 1; }
.ref { stroke: var(--muted); stroke-width: 1; stroke-dasharray: 2 3; }
.tick, .axis { fill: var(--muted); font-size: 11px; }
.line { fill: none; stroke-width: 2; stroke-linejoin: round; }
.line.dashed { stroke-dasharray: 5 4; }
.s1 { stroke: var(--series-1); } .s2 { stroke: var(--series-2); } .s3 { stroke: var(--series-3); } .s4 { stroke: var(--series-4); }
.d1 { fill: var(--series-1); } .d2 { fill: var(--series-2); } .d3 { fill: var(--surface-1); stroke: var(--series-3); stroke-width: 2; }
.d4 { fill: var(--series-4); }
.direct { font-size: 11px; fill: var(--text-secondary); }
.cross { stroke: var(--muted); stroke-width: 1; }
.hit { fill: transparent; }
.tip { position: absolute; pointer-events: none; background: var(--surface-1); border: 1px solid var(--rule); border-radius: 6px;
  padding: 6px 8px; font-size: 12px; color: var(--text-primary); box-shadow: 0 2px 6px rgba(0,0,0,.12); white-space: nowrap; }
.tip i { display: inline-block; width: 10px; height: 2px; vertical-align: middle; margin-right: 6px; }
details { margin-top: 24px; color: var(--text-secondary); }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; font-variant-numeric: tabular-nums; font-size: 12px; color: var(--text-primary); }
th, td { padding: 3px 8px; border-bottom: 1px solid var(--rule); text-align: right; }
th { color: var(--text-secondary); font-weight: 600; }
"""

# The crosshair snaps to the nearest k that any series has; each series shows its value at that k, if it has one.
HOVER = """
for (const fig of document.querySelectorAll(".chart")) {
  const d = JSON.parse(fig.dataset.chart), svg = fig.querySelector("svg"), hit = fig.querySelector(".hit");
  const cross = fig.querySelector(".cross"), tip = fig.querySelector(".tip");
  const ks = [...new Set(d.points.flat().map(p => p[0]))].sort((a, b) => a - b);
  const xOf = k => d.left + Math.log10(k) / d.logMax * d.plot;
  hit.addEventListener("mousemove", e => {
    const p = svg.createSVGPoint(); p.x = e.clientX; p.y = e.clientY;
    const local = p.matrixTransform(svg.getScreenCTM().inverse());
    const k = ks.reduce((best, c) => Math.abs(xOf(c) - local.x) < Math.abs(xOf(best) - local.x) ? c : best, ks[0]);
    cross.setAttribute("x1", xOf(k)); cross.setAttribute("x2", xOf(k)); cross.setAttribute("visibility", "visible");
    tip.innerHTML = `k = ${k.toLocaleString()}<br>` + d.names.map((n, s) => {
      const hitPoint = d.points[s].find(q => q[0] === k);
      return hitPoint ? `<i style="background:var(--series-${s + 1})"></i>${n}: ${(hitPoint[1] * 100).toFixed(1)}%` : "";
    }).filter(Boolean).join("<br>");
    const box = fig.getBoundingClientRect();
    tip.hidden = false;
    tip.style.left = Math.min(e.clientX - box.left + 12, box.width - tip.offsetWidth) + "px";
    tip.style.top = (e.clientY - box.top + 12) + "px";
  });
  hit.addEventListener("mouseleave", () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); });
}
"""


def legend(names: list[str]) -> str:
    return "".join(
        f'<span><i class="{"dashed" if name in DASHED else ""}" style="background:var(--series-{i})"></i>{name}</span>'
        for i, name in enumerate(names, start=1)
    )


def main():
    series = {name: sweep_points(run, order) for name, (run, order) in SWEEPS.items()}
    intact = intact_rates(HERE / "refusal_set_joint")
    r_ablation = reference_line(Axes(10_000), R_ABLATION_HARMFUL, f"r ablated, {pct(R_ABLATION_HARMFUL)}")
    charts = chart("harmful", series, intact["harmful"], r_ablation, True) + chart(
        "harmless", series, intact["harmless"], "", False
    )
    title = "Refusal of Qwen-1 7B Chat with the top k units behind the refusal direction ablated"
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Refusal against k</title><style>{STYLE}</style></head>
<body><main class="viz-root">
<h1>{title}</h1>
<p class="sub">Units of layers 0 to 17, ranked by how much of the refusal direction r (layer 18 input) they rebuild, set to a fixed value at every position.
Joint: MLP neurons and attention head dimensions ranked together. MLP-only: MLP neurons alone.</p>
<div class="legend">{legend(list(series))}</div>
<div class="charts">{charts}</div>
{table(series)}
</main><script>{HOVER}</script></body></html>"""
    (HERE / "report.html").write_text(page)
    print(f"[saved] {HERE / 'report.html'}")


if __name__ == "__main__":
    main()
