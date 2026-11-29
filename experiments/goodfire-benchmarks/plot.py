"""Benchmark change against the first ablated layer, per part (MLP, attention, both), per band. CPU, seconds.

    python experiments/goodfire-benchmarks/plot.py [run_id]

- Reads <run_id>/intact.json and <run_id>/arms/*.json next to this script (run_id defaults to qwen1).
- One chart per benchmark and band: change in accuracy (points) against k, layers k to the last ablated.
  - Solid lines: band arms, one per part. Hollow markers at k = 0: the random control of each part.
  - The shaded band around zero is the intact model's ±1.96 SEM scale, read from the k = 0 band arm of each part.
- Metrics: `acc` for multiple choice (as Goodfire's Table 1), `flexible` for GSM8K (Qwen-1 Chat often omits `####`).
- Writes <run_id>/report.html, with every value and its ±1.96 SEM in a table.
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
PARTS = ["mlp", "attn", "both"]
PART_LABEL = {"mlp": "MLP neurons", "attn": "attention writers", "both": "both"}
METRIC = {"gsm8k": "flexible"}
WIDTH, HEIGHT = 420, 240
LEFT, RIGHT, TOP, BOTTOM = 48, 16, 14, 36


def load(run: Path) -> tuple[dict, list[dict]]:
    intact = json.loads((run / "intact.json").read_text())
    arms = [json.loads(p.read_text()) for p in sorted((run / "arms").glob("*.json"))]
    return intact, arms


def metric(bench: str) -> str:
    return METRIC.get(bench, "acc")


def intact_accuracy(intact: dict, bench: str) -> float:
    bits = intact["benchmarks"][bench]["items"][metric(bench)]
    return 100 * bits.count("1") / len(bits)


def change(arm: dict, bench: str) -> dict:
    return arm["benchmarks"][bench]["changes"][metric(bench)]


def select(arms: list[dict], part: str, band: list[str], kind: str) -> list[dict]:
    rows = [a for a in arms if a["arm"]["part"] == part and a["arm"]["band"] == band and a["arm"]["kind"] == kind]
    return sorted(rows, key=lambda a: a["arm"]["start"])


def nice_range(values: list[float]) -> tuple[float, float]:
    low, high = min(values + [0.0]), max(values + [0.0])
    step = next(s for s in (1, 2, 5, 10, 20, 25, 50) if (high - low) / s <= 6)
    return step * (low // step), step * -(-high // step)


def chart(title: str, last: int, series: dict[str, list[tuple[int, float]]], random: dict[str, float]) -> str:
    values = [v for pts in series.values() for _, v in pts] + list(random.values())
    low, high = nice_range(values)
    x = lambda k: LEFT + k * (WIDTH - LEFT - RIGHT) / last  # noqa: E731
    y = lambda v: TOP + (high - v) / (high - low) * (HEIGHT - TOP - BOTTOM)  # noqa: E731
    step = (high - low) / 4
    grid = "".join(
        f'<line class="grid{" zero" if abs(low + i * step) < 1e-9 else ""}" x1="{LEFT}" x2="{WIDTH - RIGHT}" y1="{y(low + i * step):.1f}" y2="{y(low + i * step):.1f}"/>'
        f'<text class="tick" x="{LEFT - 6}" y="{y(low + i * step) + 4:.1f}" text-anchor="end">{low + i * step:+g}</text>'
        for i in range(5)
    )
    ks = sorted({k for pts in series.values() for k, _ in pts})
    xticks = "".join(f'<text class="tick" x="{x(k):.1f}" y="{HEIGHT - BOTTOM + 16}" text-anchor="middle">{k}</text>' for k in ks)
    lines = "".join(
        f'<polyline class="line s{PARTS.index(p) + 1}" points="{" ".join(f"{x(k):.1f},{y(v):.1f}" for k, v in pts)}"/>'
        + "".join(f'<circle class="dot f{PARTS.index(p) + 1}" cx="{x(k):.1f}" cy="{y(v):.1f}" r="3"/>' for k, v in pts)
        for p, pts in series.items()
    )
    markers = "".join(
        f'<circle class="marker s{PARTS.index(p) + 1}" cx="{x(0):.1f}" cy="{y(v):.1f}" r="5"/>' for p, v in random.items()
    )
    return f"""<figure class="chart"><figcaption>{title}</figcaption>
<svg viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-label="{title}">{grid}{xticks}
<text class="axis" x="{(LEFT + WIDTH - RIGHT) / 2}" y="{HEIGHT - 4}" text-anchor="middle">first ablated layer k</text>
{lines}{markers}</svg></figure>"""


def table(benches: list[str], intact: dict, arms: list[dict]) -> str:
    head = "".join(f"<th>{b} ({metric(b)})</th>" for b in benches)
    body = "<tr><td>intact</td>" + "".join(f"<td>{intact_accuracy(intact, b):.1f}</td>" for b in benches) + "</tr>"
    for a in arms:
        cells = "".join(f"<td>{change(a, b)['change']:+.1f} ± {1.96 * change(a, b)['sem']:.1f}</td>" for b in benches)
        body += f"<tr><td>{a['name']}</td>{cells}</tr>"
    return f'<div class="scroll"><table><tr><th>arm</th>{head}</tr>{body}</table></div>'


STYLE = """
:root { color-scheme: light; --surface-1: #fcfcfb; --text-primary: #0b0b0b; --text-secondary: #52514e; --muted: #8a8984;
  --rule: #e3e2de; --series-1: #2a78d6; --series-2: #eb6834; --series-3: #1f9e6e; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { color-scheme: dark; --surface-1: #1a1a19;
  --text-primary: #f0efec; --text-secondary: #c3c2b7; --rule: #34332f; --series-1: #3987e5; --series-2: #d95926; --series-3: #2fb383; } }
body { margin: 0; background: var(--surface-1); }
main { color: var(--text-primary); font: 14px/1.4 system-ui, sans-serif; padding: 24px 16px; max-width: 1400px; margin: auto; }
h1 { font-size: 18px; margin: 0 0 6px; } p { color: var(--text-secondary); margin: 0 0 12px; }
.legend { display: flex; flex-wrap: wrap; gap: 16px; color: var(--text-secondary); font-size: 13px; margin-bottom: 12px; }
.legend i { display: inline-block; width: 16px; height: 3px; vertical-align: middle; margin-right: 6px; }
.grid-3 { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 20px; }
h2 { font-size: 15px; margin: 24px 0 8px; }
.chart { margin: 0; } .chart figcaption { font-weight: 600; font-size: 13px; }
svg { width: 100%; height: auto; display: block; }
.grid { stroke: var(--rule); } .grid.zero { stroke: var(--muted); }
.tick, .axis { fill: var(--muted); font-size: 11px; }
.line { fill: none; stroke-width: 2; }
.s1 { stroke: var(--series-1); } .s2 { stroke: var(--series-2); } .s3 { stroke: var(--series-3); }
.f1 { fill: var(--series-1); } .f2 { fill: var(--series-2); } .f3 { fill: var(--series-3); }
.marker { fill: var(--surface-1); stroke-width: 2; }
.scroll { overflow-x: auto; margin-top: 24px; }
table { border-collapse: collapse; font-variant-numeric: tabular-nums; font-size: 12px; }
th, td { padding: 3px 8px; border-bottom: 1px solid var(--rule); text-align: right; white-space: nowrap; }
th { color: var(--text-secondary); } td:first-child, th:first-child { text-align: left; }
"""


def main():
    run = HERE / (sys.argv[1] if len(sys.argv) > 1 else "qwen1")
    intact, arms = load(run)
    benches = list(intact["benchmarks"])
    last = max(a["arm"]["layers"][-1] for a in arms)
    bands = sorted({tuple(a["arm"]["band"]) for a in arms}, key=lambda b: b[0], reverse=True)
    sections = ""
    for band in bands:
        charts = ""
        for bench in benches:
            series = {
                p: [(a["arm"]["start"], change(a, bench)["change"]) for a in select(arms, p, list(band), "band")]
                for p in PARTS
                if select(arms, p, list(band), "band")
            }
            random = {p: change(r[0], bench)["change"] for p in PARTS if (r := select(arms, p, list(band), "random"))}
            title = f"{bench} ({metric(bench)}), intact {intact_accuracy(intact, bench):.1f}"
            charts += chart(title, last, series, random)
        sections += f"<h2>Band {band[0]} / {band[1]}</h2><div class='grid-3'>{charts}</div>"
    legend = "".join(
        f'<span><i style="background:var(--series-{i})"></i>{PART_LABEL[p]}</span>' for i, p in enumerate(PARTS, start=1)
    )
    legend += "<span>hollow marker at k = 0: random control</span>"
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Benchmarks under band ablation</title><style>{STYLE}</style></head>
<body><main>
<h1>Benchmarks under band ablation: {run.name}</h1>
<p>Change in accuracy (points) against the intact model on the same items, layers k to {last} ablated, median replacement.</p>
<div class="legend">{legend}</div>
{sections}
{table(benches, intact, arms)}
</main></body></html>"""
    (run / "report.html").write_text(page)
    print(f"[saved] {run / 'report.html'}")


if __name__ == "__main__":
    main()
