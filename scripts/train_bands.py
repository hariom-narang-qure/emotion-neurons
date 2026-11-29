"""Band thresholds per neuron, learned by gradient descent on a frozen model. GPU.

    python scripts/train_bands.py --config experiments/goodfire-learned-thresholds/train_l24_w2.yaml

- See `emotion_neurons.learned_bands`. Needs a poles.py run with the start band and the replacement (e.g. `p50`).
- Writes results/<run_id>/thresholds.safetensors: `lo`, `hi`, `replacement`, `start_lo`, `start_hi` as [layer, neuron]
  and `layers`. `scripts/ablation.py` scores it with `low: lo`, `high: hi`, `replacement: replacement`.
- Writes results/<run_id>/training.json: the config, every step, and how the thresholds moved per layer.
"""

import json
import random
import sys
import time

import torch

from emotion_neurons.ablation import load_poles, text_batches
from emotion_neurons.config import BandTrainingRunConfig, load_run_config
from emotion_neurons.learned_bands import LearnedBands, save_thresholds, summary, train
from emotion_neurons.models import adapter_for
from emotion_neurons.poles import collect_windows


def main():
    cfg = load_run_config(BandTrainingRunConfig, sys.argv[1:])
    t0 = time.time()
    adapter = adapter_for(cfg.model)
    model, tokenizer = adapter.load(cfg.device)
    layers = cfg.training.layers(model.config.num_hidden_layers)
    poles = load_poles(cfg.thresholds, cfg.low, cfg.high, model.device, cfg.replacement)
    bands = LearnedBands(poles, layers, cfg.training.eps).to(model.device)

    windows = collect_windows(cfg.text, tokenizer)
    random.Random(cfg.seed).shuffle(windows)
    batches = list(text_batches(windows, tokenizer.pad_token_id, cfg.text.batch_size, cfg.text.skip_first, model.device))
    steps = train(model, adapter, bands, batches, cfg.training)

    cfg.result_dir.mkdir(parents=True, exist_ok=True)
    save_thresholds(bands, cfg.result_dir / "thresholds.safetensors")
    out = {
        "model": cfg.model.name,
        "thresholds": str(cfg.thresholds),
        "start_band": [cfg.low, cfg.high],
        "replacement": cfg.replacement,
        "training": cfg.training.model_dump(),
        "layers": layers,
        "seconds": time.time() - t0,
        "peak_memory_gb": torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None,
        "bands": [b.model_dump() for b in summary(bands)],
        "steps": [s.model_dump() for s in steps],
    }
    (cfg.result_dir / "training.json").write_text(json.dumps(out, indent=1))
    for b in out["bands"]:
        print(
            f"[bands] layer {b['layer']}: never ablated {b['never_ablated']}, "
            f"d_lo {b['low_offset_quantiles']}, d_hi {b['high_offset_quantiles']}"
        )
    print(f"[saved] {cfg.result_dir}/thresholds.safetensors")
    print(f"[total] {time.time() - t0:.0f}s, peak {out['peak_memory_gb']}")


if __name__ == "__main__":
    main()
