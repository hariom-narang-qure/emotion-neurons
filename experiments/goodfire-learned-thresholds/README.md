# Goodfire sparsity on Qwen-1 7B Chat: band thresholds learned by gradient descent

Learn `lo` and `hi` per neuron, instead of one percentile band for every neuron (issue #43).

- A fixed percentile gives every neuron the same active share. Learned thresholds give the lowest KL at a given active share.
- One run per sparsity weight (`lambda`) gives one point of the frontier of active share against KL.
- Result: at layers 24 to 31, learned thresholds beat every percentile band by a wide margin.
  - `lambda` 2: active share 0.050 and KL 0.046. The p3/p97 band: active share 0.061 and KL 0.225.
  - The learned frontier reaches the KL of p10/p90 (0.050) with a quarter of its active cells.

## What exists

- `src/emotion_neurons/learned_bands.py`: the gate, the trainable thresholds, the loss, the training loop.
- `scripts/train_bands.py`, with `BandTraining` and `BandTrainingRunConfig` in `config.py`.
- `tests/test_learned_bands.py`: the gate's forward pass equals `band_mask` plus `torch.where`, also where `lo > hi`;
  the threshold gradients equal the closed form of the kernel, by plain loops; the value gradient passes only outside the band.
- Configs in this folder, with each run's output in the folder of the same name:
  - `poles_qwen1.yaml`: the poles run of `goodfire-median` again (p1 to p99, p50, band mean).
  - `baseline_k24_p{1,3,5,10}.yaml`: the fixed percentile bands with the median, layers 24 to 31, and their random controls.
  - `train_k24_<run>.yaml` and `ablation_k24_<run>.yaml`: one learned band and its held-out score, per run:
    `lambda` 0.5, 1, 2, 4, 8 (eps 0.05, lr 0.01); `lambda` 2 with eps 0.02 and 0.1; `lambda` 2 with lr 0.003 and 0.03.
  - `uniform_offsets.py` and `ablation_uniform_k24_lambda2.yaml`: the uniform control (below).
  - `plot.py`: `report.html`, the frontier plot, and its screenshot `frontier.png`.
- `logs/`: the output of every run.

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
- Text: the same three corpora as the poles run. Training reads 200k tokens per corpus past the first 105k.
  The held-out score reads 35k per corpus past the first 70k. The two never overlap.

## Run

On a local H200, not Colab. Poles 394s; each training run 111-117s (707 steps of batch 4, 0.13s per step, peak 18.4 GB); each score about 90s.

```
python scripts/poles.py --config experiments/goodfire-learned-thresholds/poles_qwen1.yaml
python scripts/ablation.py --config experiments/goodfire-learned-thresholds/baseline_k24_p3.yaml          # and p1, p5, p10
python scripts/train_bands.py --config experiments/goodfire-learned-thresholds/train_k24_lambda2.yaml   # and every other train_*.yaml
python scripts/ablation.py --config experiments/goodfire-learned-thresholds/ablation_k24_lambda2.yaml   # and every other ablation_*.yaml
python experiments/goodfire-learned-thresholds/uniform_offsets.py train_k24_lambda2
python experiments/goodfire-learned-thresholds/plot.py
```

### The poles do not match the Colab runs

- The handoff asked that p3, p97, p5 and p95 equal `goodfire-sweep-final` exactly. They do not.
  - The local corpus is 210,389 tokens, not 210,676. The windows come from a shuffled stream of each dataset from the Hub.
    Which documents come out differs between this machine and Colab.
  - p5 and p95 differ from `goodfire-sweep-final/poles_qwen1_p5` by 1.3% of the band width at the median neuron.
  - Two local runs give bit-identical files. So the local runs are deterministic.
- The held-out text comes from the same streams, so it differs from the Colab runs too.
  - So every baseline was run again here, on the same poles file and held-out text as the learned bands.
  - The Colab baselines of the handoff (p5/p95: KL 0.132, p3/p97: KL 0.224) agree with the local ones (0.132, 0.225).

## Results

![Learned band frontier](frontier.png)

Layers 24 to 31, median replacement, 105k held-out tokens. Active share: the cells left as they are.

| band | active share | KL per position | loss change |
|---|---|---|---|
| p10/p90 | 0.205 | 0.050 | +0.051 |
| p5/p95 (the start band) | 0.103 | 0.132 | +0.141 |
| p3/p97 | 0.061 | 0.225 | +0.238 |
| p1/p99 | 0.020 | 0.504 | +0.515 |
| learned, `lambda` 0.5 | 0.085 | 0.029 | +0.017 |
| learned, `lambda` 1 | 0.065 | 0.036 | +0.022 |
| learned, `lambda` 2 | 0.050 | 0.046 | +0.030 |
| learned, `lambda` 4 | 0.038 | 0.059 | +0.041 |
| learned, `lambda` 8 | 0.028 | 0.078 | +0.057 |
| uniform offsets of `lambda` 2 | 0.040 | 0.421 | +0.440 |

- Every learned band sits far below the percentile line.
  - At the active share of p3/p97, the learned bands have about a fifth of its KL.
  - `lambda` 8 is near the sparsity of p1/p99 (0.028 against 0.020) at a sixth of its KL (0.078 against 0.504).
- Training starts at the p5/p95 band. Both KL and active share fall from there: KL 0.125 to 0.046, active share 0.103 to 0.050 (`lambda` 2).
- No overfitting: the mean of the last 50 training steps equals the held-out score, for every `lambda` (e.g. KL 0.046, active share 0.050).
- Random controls (as many cells, random neurons): KL 1.2 to 1.9 at every point. The band choice matters, not the count.

### The gain comes from each neuron's own thresholds

- The learned bands widen most neurons on both sides. At `lambda` 2 the median offsets are -0.36 (`d_lo`) and +0.36 (`d_hi`) of the start width.
- The uniform control moves every neuron of a layer by that layer's median offsets. It does not use the per-neuron offsets.
  - Result: KL 0.421 at active share 0.040. That is on the percentile line, between p3/p97 and p1/p99.
- So widening alone does not help. The gain is in which neurons move how far.
- How far the thresholds moved, against the poles:

| run | `lo` below p1 | `hi` above p99 | both | `lo` above p10 | `hi` below p90 | never ablated |
|---|---|---|---|---|---|---|
| `lambda` 0.5 | 3.5% | 3.4% | 0.1% | 3.8% | 3.9% | 2 |
| `lambda` 2 | 11.2% | 11.1% | 1.5% | 1.1% | 1.1% | 0 |
| `lambda` 8 | 40.1% | 40.2% | 14.1% | 0.5% | 0.6% | 0 |

- At `lambda` 8, 40% of neurons keep only one tail (one threshold past p1 or p99), and 14% are ablated almost always.
- A few neurons narrow their band instead (`lo` above p10 or `hi` below p90). They are the ones whose middle values matter.

### eps and lr

- eps 0.02 and 0.1 (at `lambda` 2) land on the same curve: active share 0.056 and 0.046, KL 0.044 and 0.048.
- lr 0.003 and 0.03 move the point along the curve, near `lambda` 1 and `lambda` 4.
  - lr 0.03 reaches a lower training loss than 0.01 (0.136 against 0.143). One epoch at lr 0.01 has not fully converged.
  - But on held-out text, its point is no better than the `lambda` curve. So the frontier, not the exact optimum, is what one epoch gives.

## Still to do

- Then k = 16 and k = 0, and the refusal rate under the learned thresholds.
- Plots of the sorted activations of single neurons, with `lo`, `hi` and the median as vertical lines.
  - The thresholds files have what this needs. The activations come from `poles.layer_activations`.
- More epochs or a higher lr, to see if the frontier itself moves down.

## Risks

- A threshold far out in a tail sees almost no tokens inside its kernel, so it stops moving.
- Adam moves every threshold by about lr per step, whatever the size of its gradient.
  - After the first 6 steps, almost every offset was +/-0.05 (6 x lr). A noisy gradient still makes full steps.
  - The uniform control and the held-out scores say the result is not this noise. But single neurons may still carry some.
- Windows are shuffled once with `seed`, so one batch mixes the three corpora.
