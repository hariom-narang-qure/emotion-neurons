"""The median against the band mean, per neuron, in units of the band width. CPU, seconds.

    python experiments/goodfire-median/compare.py

- Reads the poles of this experiment and the stored band means of goodfire-sweep-final.
- First checks that this run reproduces the stored quantiles and the p3/p97 band mean: same text and seed.
- Per neuron: (p50 - band mean) / (high - low), for p3/p97 and p5/p95.
- Prints, per layer, quantiles of that offset and of its absolute value; writes offsets.json next to this script.
"""

import json
from pathlib import Path

import torch
from jaxtyping import Float
from safetensors.torch import load_file
from torch import Tensor

HERE = Path(__file__).parent
SWEEP = HERE.parent / "goodfire-sweep-final"
BANDS = {"p3/p97": ("p3", "p97", "poles_qwen1"), "p5/p95": ("p5", "p95", "poles_qwen1_p5")}
SUMMARY_QUANTILES = [0.01, 0.10, 0.50, 0.90, 0.99]

LayerNeuron = Float[Tensor, "layer neuron"]


def thresholds(path: Path) -> dict[str, Tensor]:
    return load_file(str(path / "thresholds.safetensors"))


def max_abs_difference(a: Tensor, b: Tensor) -> float:
    return float((a - b).abs().max())


def reproduction_check(ours: dict[str, Tensor]) -> dict[str, float]:
    """Largest absolute difference of each stored tensor against this run's same tensor."""
    out = {}
    for low, high, run in BANDS.values():
        stored = thresholds(SWEEP / run)
        for name in (low, high):
            out[f"{run}/{name}"] = max_abs_difference(stored[name], ours[name])
    out["poles_qwen1/mean"] = max_abs_difference(thresholds(SWEEP / "poles_qwen1")["mean"], ours["mean"])
    return out


def scaled_offset(median: LayerNeuron, mean: LayerNeuron, low: LayerNeuron, high: LayerNeuron) -> LayerNeuron:
    return (median - mean) / (high - low)


def per_layer_summary(offset: LayerNeuron) -> list[dict]:
    q = torch.tensor(SUMMARY_QUANTILES)
    signed = torch.quantile(offset, q, dim=1).T
    absolute = torch.quantile(offset.abs(), q, dim=1).T
    return [
        {
            "layer": layer,
            "mean": float(offset[layer].mean()),
            "signed": dict(zip(map(str, SUMMARY_QUANTILES), signed[layer].tolist())),
            "abs": dict(zip(map(str, SUMMARY_QUANTILES), absolute[layer].tolist())),
        }
        for layer in range(offset.shape[0])
    ]


def print_summary(band: str, rows: list[dict]) -> None:
    print(f"\n{band}: (p50 - band mean) / band width, per layer")
    print("layer   mean     p1    p10    p50    p90    p99 | |p50| |p90| |p99|")
    for r in rows:
        s, a = r["signed"], r["abs"]
        print(
            f"{r['layer']:>5} {r['mean']:+.3f} "
            + " ".join(f"{s[k]:+.3f}" for k in map(str, SUMMARY_QUANTILES))
            + " | "
            + " ".join(f"{a[k]:.3f}" for k in ("0.5", "0.9", "0.99"))
        )


def main():
    ours = thresholds(HERE / "poles_qwen1")
    check = reproduction_check(ours)
    print("reproduction, max abs difference:", json.dumps(check, indent=1))
    out = {"reproduction": check, "bands": {}}
    for band, (low, high, run) in BANDS.items():
        mean = thresholds(SWEEP / run)["mean"]
        rows = per_layer_summary(scaled_offset(ours["p50"], mean, ours[low], ours[high]))
        print_summary(band, rows)
        out["bands"][band] = rows
    (HERE / "offsets.json").write_text(json.dumps(out, indent=1))
    print(f"\n[saved] {HERE / 'offsets.json'}")


if __name__ == "__main__":
    main()
