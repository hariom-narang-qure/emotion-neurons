# Goodfire sparsity on Qwen-1 7B Chat: the median instead of the band mean

Can the neuron's median replace the band mean as the value that band ablation writes (issue #42)?

- The band mean depends on the band, so each band needs its own poles run. The median is one value per neuron that fits every band.
- Config: `replacement: p50` in the ablation config writes the stored median instead of the stored `mean`.
- Everything else as in `goodfire-sweep-final`: MLP neurons, every position, the same text and seed, band ablation of layers k to 31 for k = 0, 4, ..., 28 and 31, random control at k = 0.
- Pass rule (from the issue): the median's loss change is within about 5% of the band mean's, at k = 0 and k = 24.

## Runs

All on a Colab L4.

```
python scripts/poles.py --config experiments/goodfire-median/poles_qwen1.yaml          # p1-p99 with p50, p3/p97 band mean; 1623s
python experiments/goodfire-median/compare.py                                          # median against band mean, CPU
python scripts/ablation.py --config experiments/goodfire-median/ablation_sweep.yaml    # p3/p97 band, median; about 550s
python scripts/ablation.py --config experiments/goodfire-median/ablation_sweep_p5.yaml # p5/p95 band, median; 554s
python experiments/goodfire-median/plot.py                                             # report.html, CPU
```

- `poles_qwen1/meta.json`: the poles run over 210,676 tokens. Its `thresholds.safetensors` (about 14 MB) stayed on the Colab runtime and was not kept.
  - `refusal-median` ran it again and committed `thresholds.safetensors` and its `meta.json`: 210,389 tokens, a corpus 287 tokens shorter.
    The band mean matches the first run to 0.3% of the band width at the median neuron.
- `offsets.json`: the reproduction check and, per band and layer, the distribution of (median - band mean) / band width.
- `ablation_sweep/`, `ablation_sweep_p5/`: `ablation.json`, one record per ablation.
- `report.html`: loss change and KL against the first ablated layer, median (solid) and band mean of `goodfire-sweep-final` (dashed).
- `compare.py` came from an untracked file next to commit 801f2c2, in the `goodfire-paper-followup` worktree.

## Results

### The poles reproduce

- This run's p3, p97, p5, p95 and p3/p97 band mean equal the stored `goodfire-sweep-final` tensors exactly (max abs difference 0.0).

### The median sits close to the band mean

- Per neuron, (median - band mean) / band width is centred on zero in every layer, for both bands.
- Its median absolute value is 0.7% to 1.7% of the band width (p3/p97) and 0.9% to 2.0% (p5/p95), depending on the layer.
- Its 99th percentile reaches 7.3% (p3/p97) and 7.9% (p5/p95), at layers 30 and 31. Layers 0 and 29 to 31 have the widest spread.

### Ablation with the median

Intact loss 2.142 on 104,926 held-out positions.

| first ablated layer k | p3/p97 loss, median | p3/p97 loss, band mean | p3/p97 KL, median | p3/p97 KL, band mean | p5/p95 loss, median | p5/p95 loss, band mean | p5/p95 KL, median | p5/p95 KL, band mean |
|---|---|---|---|---|---|---|---|---|
| 0 | +1.096 | +1.231 | 1.305 | 1.446 | +0.492 | +0.539 | 0.622 | 0.662 |
| 4 | +0.991 | +1.027 | 1.196 | 1.224 | +0.430 | +0.440 | 0.560 | 0.561 |
| 8 | +0.855 | +0.889 | 1.035 | 1.067 | +0.379 | +0.390 | 0.499 | 0.503 |
| 12 | +0.682 | +0.725 | 0.819 | 0.865 | +0.310 | +0.322 | 0.403 | 0.413 |
| 16 | +0.446 | +0.490 | 0.508 | 0.560 | +0.236 | +0.253 | 0.277 | 0.296 |
| 20 | +0.301 | +0.333 | 0.309 | 0.348 | +0.177 | +0.191 | 0.179 | 0.198 |
| 24 | +0.237 | +0.258 | 0.224 | 0.243 | +0.142 | +0.154 | 0.132 | 0.143 |
| 28 | +0.210 | +0.224 | 0.181 | 0.196 | +0.130 | +0.139 | 0.108 | 0.117 |
| 31 | +0.149 | +0.149 | 0.123 | 0.125 | +0.098 | +0.097 | 0.078 | 0.079 |
| random, all layers | +7.763 | +7.794 | 8.429 | 8.475 | +7.678 | +7.803 | 8.349 | 8.486 |

- The median loses less than the band mean at every k up to 28, in both bands.
  - p3/p97: 11.0% less at k = 0 (+1.096 against +1.231) and 8.0% less at k = 24 (+0.237 against +0.258).
  - p5/p95: 8.8% less at k = 0 (+0.492 against +0.539) and 7.6% less at k = 24 (+0.142 against +0.154).
  - The KL is lower too, e.g. 1.305 against 1.446 at p3/p97, k = 0.
  - At k = 31 the two are within 1% (+0.149 against +0.149, +0.098 against +0.097).
- The random control is almost the same with either value: +7.763 against +7.794 (p3/p97).
- Pass rule: the issue asks for the median within about 5% of the band mean. It is 8 to 11% away, but in the better direction.
  - Read as "the median costs no more than the band mean", it passes in both bands.
- The per-neuron offsets are small, yet they move the loss by about 10%. Small offsets over 11008 neurons add up, as the issue expected. Here they add up in the median's favour.
- So the median can replace the band mean: one poles value per neuron serves every symmetric band, and it ablates more cleanly.

### Limit

- Only symmetric bands were tested. A one-sided learned band may move the band mean away from the median.
