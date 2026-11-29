# Goodfire sparsity on Qwen-1 7B Chat: band thresholds learned by gradient descent

Learn `lo` and `hi` per neuron, instead of one percentile band for every neuron (issue #43).

- Status: code written, nothing has run on a GPU yet. This file is the handoff.
- A fixed percentile gives every neuron the same active share. Learned thresholds give the lowest KL at a given active share.
- One run per sparsity weight (`lambda`) gives one point of the frontier of active share against KL.

## What exists

- `src/emotion_neurons/learned_bands.py`: the gate, the trainable thresholds, the loss, the training loop.
- `scripts/train_bands.py`, with `BandTraining` and `BandTrainingRunConfig` in `config.py`.
- Configs in this folder:
  - `poles_qwen1.yaml`: the poles run of `goodfire-median` again. Its `thresholds.safetensors` was not kept, and training needs `p50`.
  - `train_k24_lambda2.yaml`: layers 24 to 31, `lambda` 2, start band p5/p95, median replacement, 600k tokens, batch 4.
  - `ablation_k24_lambda2.yaml`: the learned band on the held-out text with hard gates, and the random control.

## Design

- Model frozen, bf16. Trainable: `d_lo` and `d_hi` per neuron, float32, start at 0.
  - `lo = p5 + w * d_lo`, `hi = p95 + w * d_hi`, with `w = p95 - p5`. So `lr` and `eps` are in units of `w`.
- Replacement `c`: the median (`p50`), fixed. Issue #42 showed it costs less than the band mean.
- Forward: the hard band test of `ablation.band_mask`. A value strictly between `lo` and `hi` becomes `c`.
  - `lo >= hi` means the neuron is never ablated.
- Backward: the JumpReLU straight-through estimate, a rectangle kernel of width `eps * w` at each threshold.
  - `A = 1 - H(a - lo) * H(hi - a)`. The issue's sum form gives `A = 2` when `lo > hi`, so it is not used.
- Loss: KL(intact || ablated) per read position, plus `lambda` times the active share over real cells.
- No cached pass for layers 0 to 23. The model has no trainable weights, so the graph starts at layer 24.
- The trainer writes `lo`, `hi`, `replacement`, `start_lo`, `start_hi` in the poles format, so `scripts/ablation.py` scores them unchanged.

## Checked so far

- CPU only, toy tensors in bf16:
  - the gate's forward pass equals `band_mask` plus `torch.where` exactly, also where `lo > hi`;
  - the gradients of `lo` and `hi` equal the closed form of the kernel;
  - the sparsity term alone widens the band.
- Not checked: anything on the model. Memory, time per step, `eps`, `lr` and `lambda` are guesses.

## Next steps

All on a Colab L4. The first attempt got `503 Service Unavailable` from Colab four times, with another GPU runtime in use.

```
python scripts/poles.py --config experiments/goodfire-learned-thresholds/poles_qwen1.yaml                 # about 1620s
python scripts/train_bands.py --config experiments/goodfire-learned-thresholds/train_k24_lambda2.yaml     # not measured
python scripts/ablation.py --config experiments/goodfire-learned-thresholds/ablation_k24_lambda2.yaml
```

1. Poles run. Download `poles_qwen1/thresholds.safetensors` (about 14 MB) and keep it this time.
   - Its p3, p97, p5, p95 must equal `experiments/goodfire-sweep-final/poles_qwen1*/thresholds.safetensors` exactly.
2. A short training run first, e.g. `--text.corpora` cut to a few thousand tokens, to measure memory and seconds per step.
   - The model takes about 15 GB of the L4's 22.5 GB. If batch 4 does not fit, use `--text.batch-size 2`.
   - Watch the log: the KL should fall or hold while the active share moves. NaN means a bug.
3. The full `lambda` 2 run. Read `training.json`: KL and active share per step, and per layer how far `d_lo` and `d_hi` moved.
4. Score it with `ablation_k24_lambda2.yaml`. Compare with the median baselines at k = 24:
   - p5/p95: active share 0.10, loss change +0.142, KL 0.132;
   - p3/p97: active share 0.06, loss change +0.237, KL 0.224.
   - A learned band is useful if it sits below the line through these two points.
5. If it trains cleanly: a short search over `eps` (0.02, 0.05, 0.1) and `lr`, then `lambda` 0.5, 1, 2, 4, 8.
   - The baseline slope is 0.092 KL per 0.04 active share, about 2.3, so this grid brackets it.

## Still to do after the first run

- Baselines at p1/p99 and p10/p90 with the median, at k = 24, from the new poles file.
- A count of one-sided, always-ablated and never-ablated neurons, and the frontier plot against the percentile curve.
- Plots of the sorted activations of single neurons, with `lo`, `hi` and the median as vertical lines.
  - The thresholds file has what this needs. The activations come from `poles.layer_activations`.
- Then k = 16 and k = 0, and the refusal rate under the learned thresholds.
- No tests were written. A test of the gate against `band_mask` and the closed-form gradient would fit `tests/`.

## Risks

- A threshold far out in a tail sees almost no tokens inside its kernel, so it stops moving.
- A narrow `eps` gives few tokens per neuron per batch. A wide one biases the gradient.
- Windows are shuffled once with `seed`, so one batch mixes the three corpora.
