# Goodfire sparsity on Qwen-1 7B Chat: attention writers

The band ablation of `goodfire-sweep-final`, applied to the attention writers instead of the MLP neurons (issue #39).

- Unit: one coordinate of the input to `o_proj`, i.e. dimension d of head h's value-weighted output. It writes along that column of `W_O`.
  - 32 heads x 128 dims = 4096 units per layer.
  - Config: `writer: {kind: attn}`. Poles and ablation hook the `o_proj` input as they hook the `down_proj` input for MLP neurons.
- Everything else as in `goodfire-sweep-final`:
  - poles p3/p97 and p5/p95 with the in-band mean, over the same 210k tokens of general text, every position;
  - band ablation of layers k to 31, k = 0, 4, ..., 28 and 31, every position;
  - random control at k = 0: as many units per token as the band, chosen at random;
  - loss change and KL against the intact model on the same held-out text.

## Runs

All on a Colab L4.

```
python scripts/poles.py --config experiments/goodfire-attention-writers/poles_qwen1_attn.yaml          # 1375s
python scripts/poles.py --config experiments/goodfire-attention-writers/poles_qwen1_attn_p5.yaml       # 1374s
python scripts/ablation.py --config experiments/goodfire-attention-writers/ablation_sweep_attn.yaml    # 509s
python scripts/ablation.py --config experiments/goodfire-attention-writers/ablation_sweep_attn_p5.yaml # 509s
python experiments/goodfire-attention-writers/plot.py                                                  # report.html, CPU
```

- `poles_qwen1_attn/`, `poles_qwen1_attn_p5/`: `meta.json` only, over 210,676 tokens.
  - The `thresholds.safetensors` files (1.6 MB each) stayed on the Colab runtime and were not kept. Rerun the poles configs to get them.
- `ablation_sweep_attn/`, `ablation_sweep_attn_p5/`: `ablation.json`, one record per ablation.
- `report.html`: loss change and KL against the first ablated layer, attention (solid) and MLP from `goodfire-sweep-final` (dashed).

## Results

Intact loss 2.142 on 104,926 held-out positions, as in `goodfire-sweep-final`.

| first ablated layer k | attn p3/p97 loss | attn p3/p97 KL | attn p5/p95 loss | attn p5/p95 KL | MLP p3/p97 loss | MLP p5/p95 loss |
|---|---|---|---|---|---|---|
| 0 | +0.373 | 0.619 | +0.162 | 0.318 | +1.231 | +0.539 |
| 4 | +0.281 | 0.526 | +0.131 | 0.287 | +1.027 | +0.440 |
| 8 | +0.237 | 0.462 | +0.115 | 0.257 | +0.889 | +0.390 |
| 12 | +0.186 | 0.384 | +0.092 | 0.221 | +0.725 | +0.322 |
| 16 | +0.113 | 0.244 | +0.061 | 0.149 | +0.490 | +0.253 |
| 20 | +0.040 | 0.092 | +0.023 | 0.057 | +0.333 | +0.191 |
| 24 | +0.009 | 0.042 | +0.005 | 0.026 | +0.258 | +0.154 |
| 28 | +0.001 | 0.022 | -0.001 | 0.014 | +0.224 | +0.139 |
| 31 | +0.005 | 0.006 | +0.004 | 0.004 | +0.149 | +0.097 |
| random, all layers | +3.327 | 3.891 | +2.467 | 3.008 | +7.794 | +7.803 |

- Share of attention-writer cells ablated, all layers: 91.7% (p3/p97) and 88.0% (p5/p95). MLP: 94.0% and 89.9%.
- Attention writers lose far less than MLP neurons when only their tails are kept.
  - All layers at p3/p97: +0.373 against +1.231 for MLP, 30% of the MLP loss change. At p5/p95: +0.162 against +0.539, also 30%.
  - The random control loses less too: +3.33 against +7.79 at p3/p97. Attention writers matter less per cell, in band or not.
  - Against the random control, the band ablation avoids 89% of the loss for attention (1 - 0.373 / 3.327) and 84% for MLP.
- The late attention layers cost almost nothing in band.
  - Layers 20-31 at p3/p97: +0.040, against +0.333 for MLP. Layers 24-31: +0.009, against +0.258.
  - The MLP curve stays well above zero to the last layer (+0.149 at layer 31). The attention curve reaches zero by layer 24.
- So in-band attention-writer values carry little that the model uses, above all in the second half of the network. Their tails carry the rest.
