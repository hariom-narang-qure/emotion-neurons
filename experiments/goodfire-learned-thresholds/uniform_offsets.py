"""Control for a learned band: every neuron of a layer moved by the same offsets, the median learned ones. CPU, seconds.

    python experiments/goodfire-learned-thresholds/uniform_offsets.py train_k24_lambda2

- The trainer moves each neuron's thresholds in units of its start width w: `lo = start_lo + w * d_lo`.
- The learned band widened almost every neuron by a similar amount. This control asks whether the gain comes from
  each neuron's own offsets, or only from widening every band by the same share of its width.
- Per layer: `d_lo` and `d_hi` set to that layer's median learned offsets, for every neuron.
- Writes `uniform_<run>/thresholds.safetensors` next to this script, in the format `scripts/ablation.py` reads.
"""

import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

HERE = Path(__file__).parent


def offsets(t: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    width = (t["start_hi"] - t["start_lo"]).clamp(min=1e-6)  # learned_bands.MIN_WIDTH
    return (t["lo"] - t["start_lo"]) / width, (t["hi"] - t["start_hi"]) / width


def uniform_band(t: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    width = (t["start_hi"] - t["start_lo"]).clamp(min=1e-6)
    d_lo, d_hi = offsets(t)
    median_lo = d_lo.median(dim=1, keepdim=True).values
    median_hi = d_hi.median(dim=1, keepdim=True).values
    print(f"median offsets per layer: d_lo {median_lo.flatten().tolist()}, d_hi {median_hi.flatten().tolist()}")
    return {
        "layers": t["layers"],
        "lo": t["start_lo"] + width * median_lo,
        "hi": t["start_hi"] + width * median_hi,
        "replacement": t["replacement"],
    }


def main():
    run = sys.argv[1]
    learned = load_file(str(HERE / run / "thresholds.safetensors"))
    out = HERE / f"uniform_{run}"
    out.mkdir(exist_ok=True)
    save_file({k: v.contiguous() for k, v in uniform_band(learned).items()}, str(out / "thresholds.safetensors"))
    print(f"[saved] {out / 'thresholds.safetensors'}")


if __name__ == "__main__":
    main()
