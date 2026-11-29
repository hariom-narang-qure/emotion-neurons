"""Single neurons under a learned band: their sorted activations, with the start band, the learned band and the median.
GPU for the capture (one layer, about a minute), CPU for the page.

    python experiments/goodfire-learned-thresholds/neuron_plots.py train_k24_lambda2 28

- Activations: every token of the poles text (the same windows as `poles_qwen1`), one layer, `poles.layer_activations`.
- Neurons, picked from the learned offsets of that layer (in units of the start width w = p95 - p5):
  - typical: offsets nearest the layer's median offsets;
  - widened most: the largest d_hi - d_lo;
  - narrowed from below: the largest d_lo (the low threshold moved up, so more low values stay);
  - narrowed from above: the smallest d_hi;
  - one-sided: hi past p99 while lo stays above p1, the largest d_hi among those.
- Each chart: the neuron's activations sorted, as value against quantile. Cells between lo and hi are ablated to the median.
  - The y range is p0.1 to p99.9 of the neuron, so one extreme token does not flatten the curve.
- Writes neurons_<run>_l<layer>.html next to this script.
"""

import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

from emotion_neurons.config import MlpWriter, PolesRunConfig, load_run_config
from emotion_neurons.models import adapter_for
from emotion_neurons.poles import collect_windows, layer_activations

torch.set_grad_enabled(False)

HERE = Path(__file__).parent
POINTS = 400
WIDTH, HEIGHT = 340, 220
LEFT, RIGHT, TOP, BOTTOM = 52, 12, 12, 32


def capture(layer: int) -> torch.Tensor:
    cfg = load_run_config(PolesRunConfig, ["--config", str(HERE / "poles_qwen1.yaml")])
    adapter = adapter_for(cfg.model)
    model, tokenizer = adapter.load(cfg.device)
    windows = collect_windows(cfg.poles, tokenizer)
    return layer_activations(model, adapter, MlpWriter(), windows, cfg.poles, layer, tokenizer.pad_token_id)


def offsets(t: dict[str, torch.Tensor], row: int) -> tuple[torch.Tensor, torch.Tensor]:
    width = (t["start_hi"][row] - t["start_lo"][row]).clamp(min=1e-6)
    return (t["lo"][row] - t["start_lo"][row]) / width, (t["hi"][row] - t["start_hi"][row]) / width


def picks(t: dict[str, torch.Tensor], poles: dict[str, torch.Tensor], row: int, pole_row: int) -> dict[str, int]:
    d_lo, d_hi = offsets(t, row)
    typical = (d_lo - d_lo.median()).abs() + (d_hi - d_hi.median()).abs()
    one_sided = (t["hi"][row] >= poles["p99"][pole_row]) & (t["lo"][row] > poles["p1"][pole_row])
    return {
        "typical": int(typical.argmin()),
        "widened most": int((d_hi - d_lo).argmax()),
        "narrowed from below": int(d_lo.argmax()),
        "narrowed from above": int(d_hi.argmin()),
        "one-sided (low tail kept only)": int(torch.where(one_sided, d_hi, torch.full_like(d_hi, -1e9)).argmax()),
    }


def sorted_curve(values: torch.Tensor) -> list[float]:
    ordered = values.float().sort().values
    idx = torch.linspace(0, len(ordered) - 1, POINTS).round().long()
    return ordered[idx].tolist()


def hline(y: float, y_of, cls: str, label: str) -> str:
    yy = y_of(y)
    if not TOP <= yy <= HEIGHT - BOTTOM:
        return ""  # outside the clipped range
    return (
        f'<line class="{cls}" x1="{LEFT}" x2="{WIDTH - RIGHT}" y1="{yy:.1f}" y2="{yy:.1f}"/>'
        f'<text class="lab" x="{WIDTH - RIGHT - 2}" y="{yy - 3:.1f}" text-anchor="end">{label}</text>'
    )


def chart(title: str, neuron: int, curve: list[float], lines: dict[str, float], ablated: float) -> str:
    lo_v, hi_v = curve[1], curve[-2]  # about p0.1 and p99.9 of the neuron
    span = (hi_v - lo_v) or 1.0
    x_of = lambda q: LEFT + q * (WIDTH - LEFT - RIGHT)  # noqa: E731
    y_of = lambda v: TOP + (hi_v - v) / span * (HEIGHT - TOP - BOTTOM)  # noqa: E731
    clipped = [min(max(v, lo_v), hi_v) for v in curve]
    points = " ".join(f"{x_of(i / (POINTS - 1)):.1f},{y_of(v):.1f}" for i, v in enumerate(clipped))
    band = ""
    lo, hi = lines["learned lo"], lines["learned hi"]
    if lo < hi:
        top, bottom = y_of(min(hi, hi_v)), y_of(max(lo, lo_v))
        band = f'<rect class="band" x="{LEFT}" y="{top:.1f}" width="{WIDTH - LEFT - RIGHT}" height="{max(bottom - top, 0):.1f}"/>'
    refs = (
        hline(lines["start p5"], y_of, "start", "p5")
        + hline(lines["start p95"], y_of, "start", "p95")
        + hline(lines["learned lo"], y_of, "learned", "lo")
        + hline(lines["learned hi"], y_of, "learned", "hi")
        + hline(lines["median"], y_of, "median", "median")
    )
    ticks = "".join(
        f'<text class="tick" x="{LEFT - 6}" y="{y_of(v) + 4:.1f}" text-anchor="end">{v:.2f}</text>' for v in (lo_v, hi_v)
    )
    xticks = "".join(
        f'<text class="tick" x="{x_of(q):.1f}" y="{HEIGHT - BOTTOM + 14}" text-anchor="middle">{q:g}</text>' for q in (0, 0.5, 1)
    )
    return f"""<figure class="neuron"><figcaption>{title}: neuron {neuron} <span>· {ablated:.1%} of tokens ablated</span></figcaption>
<svg viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-label="sorted activations of neuron {neuron}">
{band}<polyline class="curve" points="{points}"/>{refs}{ticks}{xticks}
<text class="tick" x="{(LEFT + WIDTH - RIGHT) / 2}" y="{HEIGHT - 4}" text-anchor="middle">quantile over 210k tokens</text>
</svg></figure>"""


STYLE = """
.viz-root { color-scheme: light; --surface-1: #fcfcfb; --text-primary: #0b0b0b; --text-secondary: #52514e; --muted: #8a8984;
  --rule: #e3e2de; --curve: #257de0; --learned: #f47230; --band: rgba(244, 114, 48, .14); --start: #8a8984; }
@media (prefers-color-scheme: dark) { .viz-root { color-scheme: dark; --surface-1: #191919; --text-primary: #efefef;
  --text-secondary: #c3c2b7; --muted: #9c9c9c; --rule: #34332f; --curve: #338ced; --learned: #e76624; --band: rgba(231, 102, 36, .2); --start: #9c9c9c; } }
body { margin: 0; }
.viz-root { background: var(--surface-1); color: var(--text-primary); font: 14px/1.4 system-ui, sans-serif; padding: 24px 16px; min-height: 100vh; }
h1 { font-size: 18px; margin: 0 0 4px; } .sub { color: var(--text-secondary); margin: 0 0 16px; max-width: 760px; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 20px; max-width: 1100px; }
.neuron { margin: 0; } figcaption { font-weight: 600; font-size: 13px; } figcaption span { color: var(--text-secondary); font-weight: 400; }
svg { width: 100%; height: auto; display: block; }
.curve { fill: none; stroke: var(--curve); stroke-width: 2; }
.band { fill: var(--band); }
.learned { stroke: var(--learned); stroke-width: 1.5; } .start { stroke: var(--start); stroke-width: 1; stroke-dasharray: 4 3; }
.median { stroke: var(--text-secondary); stroke-width: 1; stroke-dasharray: 1 3; }
.lab, .tick { font-size: 10px; fill: var(--muted); }
"""


def main():
    run, layer = sys.argv[1], int(sys.argv[2])
    t = load_file(str(HERE / run / "thresholds.safetensors"))
    poles = load_file(str(HERE / "poles_qwen1" / "thresholds.safetensors"))
    row, pole_row = t["layers"].tolist().index(layer), poles["layers"].tolist().index(layer)
    acts = capture(layer)
    charts = ""
    for title, n in picks(t, poles, row, pole_row).items():
        values = acts[:, n]
        lines = {
            "start p5": float(t["start_lo"][row, n]),
            "start p95": float(t["start_hi"][row, n]),
            "learned lo": float(t["lo"][row, n]),
            "learned hi": float(t["hi"][row, n]),
            "median": float(t["replacement"][row, n]),
        }
        ablated = float(((values.float() > lines["learned lo"]) & (values.float() < lines["learned hi"])).float().mean())
        charts += chart(title, n, sorted_curve(values), lines, ablated)
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Learned band neurons</title><style>{STYLE}</style></head>
<body><main class="viz-root">
<h1>Single neurons of layer {layer} under the learned band of {run}</h1>
<p class="sub">Each curve is one MLP neuron's activations over the poles text, sorted. Values inside the shaded learned band (orange lines lo and hi)
are set to the median (dotted). The dashed gray lines are the start band, p5 and p95.</p>
<div class="grid">{charts}</div>
</main></body></html>"""
    out = HERE / f"neurons_{run}_l{layer}.html"
    out.write_text(page)
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
