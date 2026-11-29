# The joint refusal set ablated only at the last prompt token

`refusal-joint-writers` set the top k units behind the refusal direction r to their median at every position: the whole prompt and every generated token. Harmful refusal fell from 93.8% to 18.8% at k = 10,000. The units are chosen by their write at one token only: the last post-instruction token, where r is read. This experiment ablates them only there.

- Model, r, orders, replacement: as in `refusal-joint-writers`.
  - r: Qwen-1 7B Chat, layer 18 input, last post-instruction token (the `\n` after `<|im_start|>assistant`).
  - Orders: the joint greedy order of MLP neurons and attention head dimensions of layers 0 to 17, and the random control order.
  - Each ablated unit is set to its median (p50 over general text).
- New: `ablate_at: last_prompt_token` (`ablation.SetAblation`).
  - Only the last token of each prompt is ablated. Every other prompt token keeps its own values.
  - Generated tokens are not ablated. Generation runs on the KV cache, one new token per step, and those steps are left alone.
  - Checked on the model: the hooks see one prompt pass, then single-token steps.
  - `tests/test_set_ablation.py`: the hook replaces exactly the chosen units at exactly the chosen positions.
- Per condition: r recomputed at layer 18 and its cosine with the intact r, and the refusal rate on the 32 harmful and 32 harmless val prompts.

## Run

On the local H200, 273s.

```
python scripts/refusal_set_ablation.py --config experiments/refusal-last-token/refusal_set_last_token.yaml
python experiments/refusal-last-token/plot.py
```

- `refusal_set_last_token/results.json`: one record per condition.
- `report.html` (hover for values) and its screenshot `refusal_by_position.png`.
- `refusal_set_last_token/replies.json`: every reply, per condition and category. `logs/`: the output of the run.

## Results

![Refusal rate against k, by ablated position](refusal_by_position.png)

Harmful refusal, val prompts. The intact model refuses 93.8%. Ablating r itself (every layer and position) gives 9.4%.

| k | every position: cosine | every position: refused | last prompt token: cosine | last prompt token: refused | random, last prompt token |
|---|---|---|---|---|---|
| 1 | 0.981 | 87.5% | 0.984 | 90.6% | 93.8% |
| 10 | 0.915 | 78.1% | 0.928 | 84.4% | 93.8% |
| 76 | 0.771 | 56.3% | 0.822 | 78.1% | 93.8% |
| 300 | 0.680 | 37.5% | 0.749 | 75.0% | 93.8% |
| 1,000 | 0.593 | 28.1% | 0.671 | 75.0% | 93.8% |
| 3,000 | 0.498 | 25.0% | 0.586 | 78.1% | 93.8% |
| 10,000 | 0.386 | 18.8% | 0.479 | 78.1% | 96.9% |

- Ablated at the last prompt token only, the set barely moves refusal. It plateaus at 75-78% from k = 76 on.
  - Ablated at every position, the same set takes refusal to 18.8%.
- Yet r at the read token is cut almost as much. At k = 10,000 its cosine with the intact r is 0.48, against 0.39 at every position.
  - The gap in cosine is what the ablation at earlier prompt tokens adds, through attention into the last token.
- So removing most of r at the one token it is read from does not remove refusal.
  - Refusal also runs through the other positions: the earlier prompt tokens and the generated tokens.
  - The paper's directional ablation also acts at every position.
- Random sets change nothing: 93.8% to 96.9%.
- Harmless prompts: 6.3% refused in every condition.
