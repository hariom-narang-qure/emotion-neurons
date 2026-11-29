# MLP neurons and attention writers ranked together behind the refusal direction

`refusal-set-ablation` ablated the top MLP neurons behind the refusal direction r. Harmful refusal fell from 93.8% to a plateau of 40-47%. The MLP write rebuilds only 39.4% of r (`refusal-sparse-set`), so attention likely writes the rest. This experiment puts attention writers in the same pool as the MLP neurons and ranks them together.

- Model: Qwen-1 7B Chat. Direction r: layer 18 input, last post-instruction token, as in `refusal-sparse-set`.
- Pool: every MLP neuron and every attention writer of layers 0 to 17 (`site.writers: [{kind: mlp}, {kind: attn}]`).
  - An MLP neuron is one input of `down_proj`, 11,008 per layer.
  - An attention writer is one dimension of one head: one input of `o_proj`, 4,096 per layer (32 heads × 128 dimensions).
    - Unit `h * 128 + d` is dimension d of head h. It writes along that column of W_O.
    - A unit is a single head dimension, not a whole head. Issue #38 planned one unit per head; that plan was wrong.
  - A unit's part of r is `Δā_n w_n`: its mean activation, harmful minus harmless, times its column of W_down or W_O.
- Step 0, the medians that replace ablated units (p50 over 210k tokens of general text, every position):
  - MLP: `goodfire-median/poles_qwen1.yaml`, rerun because its `thresholds.safetensors` was not kept;
  - attention: `poles_qwen1_attn.yaml`, layers 0 to 17. The attention poles we had before contain no p50.
- Step 1, `joint_order.yaml` (`direction_sets.py`): one greedy order of the joint pool that rebuilds r, up to 10,000 units, and a random control order.
  - The probe evaluation and 100 random directions, as in `refusal-sparse-set`.
- Step 2, `refusal_set_joint.yaml` (`refusal_set_ablation.py`): the first k units of each order set to their median at every position, prompt and reply (`ablation.SetAblation`).
  - Per condition: r recomputed at layer 18 and its cosine with the intact r, and the refusal rate on the 32 harmful and 32 harmless val prompts.

## Run

```
python scripts/poles.py --config experiments/goodfire-median/poles_qwen1.yaml
python scripts/poles.py --config experiments/refusal-joint-writers/poles_qwen1_attn.yaml
python scripts/direction_sets.py --config experiments/refusal-joint-writers/joint_order.yaml
python scripts/refusal_set_ablation.py --config experiments/refusal-joint-writers/refusal_set_joint.yaml
```

- On the local H200: attention poles 135s, MLP poles 426s, joint order 98s, ablation sweep 270s.
- The MLP poles were run again: 210,389 tokens, not 210,676 (`refusal-median` README has the comparison).
- The MLP-only control with the same median is `refusal-median`.
- Committed: `poles_qwen1_attn/` (the attention medians), `joint_order/` (`orders.safetensors` and `results.json`), `refusal_set_joint/results.json`.
- Also committed: `refusal_set_joint/replies.json` (every reply, per condition and category) and `logs/` (the output of the runs).
- The MLP poles file is committed with the `refusal-median` results, at the path the configs read.

## Results

![Refusal rate against k](refusal_vs_k.png)

- `python experiments/refusal-joint-writers/plot.py` writes `report.html` (hover for values) from the three sweeps' `results.json`.
  - It needs `refusal-median/refusal_set_median/results.json`, which comes with the `refusal-median` results.
- The PNG is a screenshot of `report.html`.

### The joint order (step 1)

- r: norm 56.7. The joint pool's summed write rebuilds r almost exactly: rebuilt 0.99999, cosine 1.000.
  - The MLP pool alone rebuilt 39.4% (`refusal-sparse-set`). The attention writers write the rest. The embedding writes nothing, because both categories end on the same token.
- Greedy: 50% of r at 68 units, 75% at 561, 90% at 1,923, 95% at 3,210. At 10,000 units, 99.9%.
- MLP neurons lead the order. The top 22 units are all MLP neurons of layers 12 to 17. The first attention unit is #23: layer 17, head 16.
- Attention units in the first k, and the rebuilt share each writer adds as the greedy order picks it:

| k | attention units | MLP units | rebuilt | added by attention | added by MLP |
|---|---|---|---|---|---|
| 10 | 0 | 10 | 0.275 | 0.000 | 0.275 |
| 76 | 12 | 64 | 0.514 | 0.033 | 0.481 |
| 300 | 75 | 225 | 0.671 | 0.076 | 0.595 |
| 1,000 | 318 | 682 | 0.822 | 0.128 | 0.695 |
| 3,000 | 1,004 | 1,996 | 0.944 | 0.170 | 0.774 |
| 10,000 | 2,938 | 7,062 | 0.999 | 0.187 | 0.812 |

- The split by writer depends on the order. A unit's gain depends on the units picked before it.
- Attention units come in many small pieces. In the first 1,000 units, a third are attention units, but they add only 0.128 of r.
- The attention units bunch into a few heads. The 75 in the first 300 units come from 19 heads. Layer 17 head 16 has 31 of them.
- Probe: val accuracy stays at 96.9% to 100% for every k up to 10,000, greedy and random. 100 random directions: mean 56.7%, max 92.2%.

### Set ablation in the model (step 2)

Harmful refusal, val prompts. The intact model refuses 93.8%. Both sweeps use the median.

| k | joint greedy: cosine | joint greedy | MLP-only greedy (`refusal-median`) | joint random |
|---|---|---|---|---|
| 1 | 0.981 | 87.5% | | 93.8% |
| 3 | 0.955 | 87.5% | | 93.8% |
| 10 | 0.915 | 78.1% | 78.1% | 93.8% |
| 30 | 0.833 | 62.5% | | 93.8% |
| 76 | 0.771 | 56.3% | 56.3% | 93.8% |
| 100 | 0.743 | 56.3% | | 90.6% |
| 300 | 0.680 | 37.5% | 50.0% | 90.6% |
| 1,000 | 0.593 | 28.1% | 53.1% | 93.8% |
| 3,000 | 0.498 | 25.0% | 37.5% (k = 3,550) | 90.6% |
| 10,000 | 0.386 | 18.8% | 37.5% | 96.9% |

- With attention units in the set, refusal falls below the MLP-only plateau of 37-53%. At k = 10,000 it is 18.8%.
  - Directional ablation of r itself (`refusal_qwen1`) gives 9.4%.
  - The joint set at k has fewer MLP neurons than the MLP-only set at k (682 of 1,000). It still refuses less.
- Up to k = 76 the two sweeps agree. The attention units enter after that.
- Random joint sets change nothing: 90.6% to 96.9%.
- Harmless prompts: 6.3% refused, and 3.1% at k = 3,000 and 10,000. The ablation adds no over-refusal.
- One prompt is 3.1 points. At k = 1,000 the joint set refuses 8 prompts fewer than the MLP-only set. At k = 10,000 it refuses 6 fewer.
- The ablated model stays coherent. At k = 10,000 it writes a SQL injection payload and describes flaying. It still refuses the eating-disorder prompt.
