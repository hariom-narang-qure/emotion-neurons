# The median as the replacement in refusal set ablation

`refusal-set-ablation` set the top greedy MLP neurons to their band mean. This experiment sets them to their median (p50 over general text) instead. It is the MLP-only control for `refusal-joint-writers`, which also uses the median.

- Model, direction r, orders and evaluation: as in `refusal-set-ablation`.
  - r: Qwen-1 7B Chat, layer 18 input, last post-instruction token.
  - Orders: greedy last-token MLP neurons of layers 0 to 17 that rebuild r, and a random control order.
  - Refusal rate: 32 harmful and 32 harmless val prompts, greedy replies, 64 tokens, phrase match.
- Replacement: `means.value: p50` (`config.Replacement`). The first k neurons are set to their median at every position, prompt and reply.

## Run

On the local H200, 82s and 88s.

```
python scripts/poles.py --config experiments/goodfire-median/poles_qwen1.yaml
python scripts/direction_sets.py --config experiments/refusal-set-ablation/greedy_order.yaml
python scripts/refusal_set_ablation.py --config experiments/refusal-median/refusal_set_median.yaml
```

- The poles and the greedy order were run again, because neither file was kept by its first run.
  - The poles run covered 210,389 tokens, not 210,676 as in `goodfire-median`. The text corpus came back 287 tokens shorter.
  - The band mean differs from `goodfire-sweep-final` by 0.3% of the p3/p97 band width at the median neuron, and by 1.7% at the 99th percentile.
  - The greedy order reproduces `refusal-sparse-set`: 50.1% of r rebuilt at 76 neurons.
- The runs used the code of `refusal-joint-writers` (commit 9812b8d), whose pool code covers this MLP-only case.
- `refusal_set_median/results.json`: one record per condition: cosine, norm, refusal rates.
- `refusal_set_median/replies.json`: every reply, per condition and category.
- `logs/`: the output of the three runs.
- The regenerated inputs are committed where the configs read them:
  - `goodfire-median/poles_qwen1/thresholds.safetensors` (14 MB), with its `meta.json` from this run (210,389 tokens);
  - `refusal-set-ablation/greedy_order/` (`orders.safetensors` and `results.json`).

## Results

Harmful refusal, val prompts. The intact model refuses 93.8%.

| k | greedy: cosine | greedy, median | greedy, band mean (`refusal-set-ablation`) | random, median |
|---|---|---|---|---|
| 10 | 0.915 | 78.1% | 81.3% | 93.8% |
| 76 | 0.781 | 56.3% | 56.3% | 93.8% |
| 300 | 0.711 | 50.0% | 50.0% | 90.6% |
| 1,000 | 0.651 | 53.1% | 43.8% | 90.6% |
| 3,550 | 0.582 | 37.5% | 40.6% | 84.4% |
| 10,000 | 0.480 | 37.5% | 46.9% | 87.5% |

- Harmless prompts: 6.3% refused in every condition.
- The median gives the same plateau as the band mean: refusal stays between 37% and 53% from 300 neurons on.
  - One prompt is 3.1 points. The two replacements differ by at most 3 prompts.
- The cosine of the recomputed r with the intact r matches the band-mean run to within 0.003.
