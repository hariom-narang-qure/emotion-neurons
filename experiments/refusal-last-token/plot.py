"""Line charts of the refusal rate against k: the joint set ablated at every position, against only at the last
prompt token. CPU, seconds.

    python experiments/refusal-last-token/plot.py

- Reuses the chart code of `refusal-joint-writers/plot.py`, imported from that folder by path.
- Reads the results.json of both sweeps. Both use the joint orders and the median.
- Writes report.html next to this script.
"""

import sys
from pathlib import Path

HERE = Path(__file__).parent
JOINT = HERE.parent / "refusal-joint-writers"
sys.path.insert(0, str(JOINT))

import plot as joint_plot  # noqa: E402  (refusal-joint-writers/plot.py)

SWEEPS = {
    "joint greedy, every position": (JOINT / "refusal_set_joint", "greedy"),
    "joint greedy, last prompt token": (HERE / "refusal_set_last_token", "greedy"),
    "joint random, every position": (JOINT / "refusal_set_joint", "random_seed0"),
    "joint random, last prompt token": (HERE / "refusal_set_last_token", "random_seed0"),
}

# refusal-joint-writers draws slot 3 as a dashed copy of slot 2; here slot 3 is its own series, so it gets its own hue.
STYLE = (
    joint_plot.STYLE
    + """
.viz-root { --series-3: #6a4ce2; } .d3 { fill: var(--series-3); stroke-width: 0; }
@media (prefers-color-scheme: dark) { .viz-root { --series-3: #9887ef; } }
"""
)


def main():
    series = {name: joint_plot.sweep_points(run, order) for name, (run, order) in SWEEPS.items()}
    intact = joint_plot.intact_rates(HERE / "refusal_set_last_token")
    r_ablated = joint_plot.R_ABLATION_HARMFUL
    r_line = joint_plot.reference_line(joint_plot.Axes(10_000), r_ablated, f"r ablated, {joint_plot.pct(r_ablated)}")
    charts = joint_plot.chart("harmful", series, intact["harmful"], r_line, True)
    charts += joint_plot.chart("harmless", series, intact["harmless"], "", False)
    title = "Refusal of Qwen-1 7B Chat: the top k units ablated at every position, or only at the last prompt token"
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Refusal by ablated position</title><style>{STYLE}</style></head>
<body><main class="viz-root">
<h1>{title}</h1>
<p class="sub">The joint order of MLP neurons and attention head dimensions of layers 0 to 17 (`refusal-joint-writers`), each unit set to its median.
Every position: the whole prompt and every generated token. Last prompt token: only the post-instruction token the refusal direction is read at.</p>
<div class="legend">{joint_plot.legend(list(series))}</div>
<div class="charts">{charts}</div>
{joint_plot.table(series)}
</main><script>{joint_plot.HOVER}</script></body></html>"""
    (HERE / "report.html").write_text(page)
    print(f"[saved] {HERE / 'report.html'}")


if __name__ == "__main__":
    main()
