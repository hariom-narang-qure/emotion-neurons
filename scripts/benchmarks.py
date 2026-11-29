"""Benchmark accuracy of the intact model and of every arm of a band-ablation sweep. GPU.

    python scripts/benchmarks.py --config experiments/goodfire-benchmarks/benchmarks_qwen1.yaml

- See `emotion_neurons.benchmarks` and `emotion_neurons.sweep`. Needs a poles.py run per writer, with every band's
  quantiles and the replacement (p50 by default).
- Writes results/<run_id>/intact.json and results/<run_id>/arms/<arm>.json, one file per arm as soon as it ends.
  - An arm whose file exists is skipped, so a rerun after a disconnect resumes.
- GSM8K replies go to runs/<run_id>/replies/<arm>.json (large, not committed).
"""

import sys
import time

import torch

from emotion_neurons.benchmarks import benchmark_for
from emotion_neurons.benchmarks.records import ArmRecord, arm_record, run_benchmarks, save_replies, summary_lines
from emotion_neurons.config import BenchmarkRunConfig, load_run_config
from emotion_neurons.models import adapter_for
from emotion_neurons.sweep import arms

torch.set_grad_enabled(False)


def main():
    cfg = load_run_config(BenchmarkRunConfig, sys.argv[1:])
    t0 = time.time()
    adapter = adapter_for(cfg.model)
    model, tokenizer = adapter.load(cfg.device)
    benches = [benchmark_for(b) for b in cfg.benchmarks]
    for bench in benches:
        bench.prepare(tokenizer)

    arms_dir = cfg.result_dir / "arms"
    arms_dir.mkdir(parents=True, exist_ok=True)
    intact_path = cfg.result_dir / "intact.json"
    if intact_path.exists():
        intact = ArmRecord.model_validate_json(intact_path.read_text())
    else:
        scores = run_benchmarks(model, tokenizer, benches)
        intact = arm_record("intact", None, scores, None)
        intact_path.write_text(intact.model_dump_json(indent=1))
        save_replies(cfg.run_dir, "intact", scores)
    print("\n".join(summary_lines(intact)))

    for spec, ablation in arms(cfg, model.config.num_hidden_layers, model.device):
        path = arms_dir / f"{spec.slug}.json"
        if path.exists():
            print(f"[skip] {spec.name}: done")
            continue
        torch.manual_seed(cfg.mask_seed)
        with ablation.applied(model, adapter):
            scores = run_benchmarks(model, tokenizer, benches)
        r = arm_record(spec.name, spec, scores, intact)
        path.write_text(r.model_dump_json(indent=1))
        save_replies(cfg.run_dir, spec.slug, scores)
        print("\n".join(summary_lines(r)))
        print(f"[elapsed] {time.time() - t0:.0f}s")

    print(f"[total] {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
