import json
import math
from pathlib import Path

import pytest
import torch

from emotion_neurons.ablation import MeanAblation, Poles, StackedAblation
from emotion_neurons.benchmarks.gsm8k import cut_at_stop, flexible_answer, greedy_replies, strict_answer, target
from emotion_neurons.benchmarks.multiple_choice import TokenizedOption, continuation_log_probs, subsample
from emotion_neurons.benchmarks.stats import paired_change
from emotion_neurons.config import AttnWriter, BenchmarkRunConfig, MlpWriter, Qwen1Model
from emotion_neurons.models.qwen1 import Qwen1Adapter, convert
from emotion_neurons.sweep import arm_specs

FIXTURE = Path(__file__).parent / "fixtures" / "qwen1_tiny"
PAD = 0


@pytest.fixture(scope="module")
def model():
    config = json.loads((FIXTURE / "config.json").read_text())
    return convert(config, [FIXTURE / "model.safetensors"], torch.float32)


@pytest.fixture(scope="module")
def adapter():
    return Qwen1Adapter(Qwen1Model(revision="fixture"))


def rows() -> list[TokenizedOption]:
    g = torch.Generator().manual_seed(0)
    lengths = [(5, 2), (3, 4), (8, 1), (2, 3), (6, 2)]
    return [
        TokenizedOption(torch.randint(1, 1000, (c,), generator=g).tolist(), torch.randint(1, 1000, (k,), generator=g).tolist())
        for c, k in lengths
    ]


def manual_log_prob(model, row: TokenizedOption) -> float:
    ids = torch.tensor([row.context + row.continuation])
    log_probs = model(input_ids=ids).logits[0].float().log_softmax(-1)
    start = len(row.context)
    return sum(float(log_probs[start + i - 1, t]) for i, t in enumerate(row.continuation))


@torch.no_grad()
def test_continuation_log_prob_matches_a_manual_pass(model):
    scores = continuation_log_probs(model, rows(), PAD, batch_size=8)
    for score, row in zip(scores, rows()):
        assert math.isclose(score, manual_log_prob(model, row), rel_tol=1e-4, abs_tol=1e-4)


def test_batched_scores_equal_unbatched(model):
    batched = continuation_log_probs(model, rows(), PAD, batch_size=3)
    single = continuation_log_probs(model, rows(), PAD, batch_size=1)
    torch.testing.assert_close(torch.tensor(batched), torch.tensor(single), atol=1e-4, rtol=1e-4)


def poles(units: int, low: float, high: float) -> Poles:
    return Poles(
        layers=[0, 1],
        low=torch.full((2, units), low),
        high=torch.full((2, units), high),
        replacement=torch.randn(2, units, generator=torch.Generator().manual_seed(1)),
    )


def test_an_empty_band_leaves_the_scores_unchanged(model, adapter):
    intact = continuation_log_probs(model, rows(), PAD, batch_size=8)
    empty = MeanAblation(poles(128, 0.0, 0.0), "band", [0, 1], writer=MlpWriter())
    with empty.applied(model, adapter):
        ablated = continuation_log_probs(model, rows(), PAD, batch_size=8)
    assert ablated == intact


def test_a_stack_of_one_equals_its_part(model, adapter):
    part = MeanAblation(poles(128, -0.01, 0.01), "band", [0, 1], writer=MlpWriter())
    with part.applied(model, adapter):
        alone = continuation_log_probs(model, rows(), PAD, batch_size=8)
    with StackedAblation([part]).applied(model, adapter):
        stacked = continuation_log_probs(model, rows(), PAD, batch_size=8)
    assert stacked == alone
    assert stacked != continuation_log_probs(model, rows(), PAD, batch_size=8), "the band must change something"


def test_both_writers_stack_the_two_hooks(model, adapter):
    mlp = MeanAblation(poles(128, -0.01, 0.01), "band", [0, 1], writer=MlpWriter())
    attn = MeanAblation(poles(64, -0.01, 0.01), "band", [1], writer=AttnWriter())
    with mlp.applied(model, adapter), attn.applied(model, adapter):
        nested = continuation_log_probs(model, rows(), PAD, batch_size=8)
    with StackedAblation([mlp, attn]).applied(model, adapter):
        stacked = continuation_log_probs(model, rows(), PAD, batch_size=8)
    assert stacked == nested


class DigitTokenizer:
    """Token t decodes to ' t'; enough for the stopping criterion and reply decoding."""

    pad_token_id = PAD
    eos_token_id = None

    def decode(self, ids: list[int]) -> str:
        return "".join(f" {t}" for t in ids)


def test_left_padded_generation_matches_one_prompt_at_a_time(model):
    prompts = [r.context + r.continuation for r in rows()]
    batched = greedy_replies(model, DigitTokenizer(), prompts, max_new_tokens=6, batch_size=5)
    single = greedy_replies(model, DigitTokenizer(), prompts, max_new_tokens=6, batch_size=1)
    assert batched == single


def test_gsm8k_answer_extraction():
    assert target("so 3 + 4 = 7\n#### 1,234") == "1234"
    assert strict_answer("She pays $5.\n#### 5") == "5"
    assert strict_answer("The answer is 5.") is None
    assert flexible_answer("3 apples, then 12 more, so $1,500.") == "1500"
    assert flexible_answer("no numbers") is None
    assert cut_at_stop("#### 4\n\nQuestion: next") == "#### 4\n\n"


def test_paired_change_matches_a_hand_computation():
    intact = [True, True, False, False, True]
    ablated = [True, False, False, True, False]
    change = paired_change(intact, ablated)  # diffs 0, -1, 0, +1, -1: mean -0.2, sample var 0.7
    assert math.isclose(change.change, -20.0)
    assert math.isclose(change.sem, 100 * math.sqrt(0.7 / 5))
    assert math.isclose(change.intact, 60.0) and math.isclose(change.ablated, 40.0)


def test_subsample_is_fixed_and_ordered():
    items = list(range(100))
    assert subsample(items, 10, 3) == subsample(items, 10, 3) == sorted(subsample(items, 10, 3))
    assert subsample(items, None, 3) == items


def test_arm_specs_cover_every_part_band_and_start():
    cfg = BenchmarkRunConfig(
        benchmarks=[{"kind": "winogrande"}],
        poles={"mlp": {"thresholds": "m"}, "attn": {"thresholds": "a"}},
        sweep={"starts": [0, 24], "random_starts": [0]},
    )
    specs = arm_specs(cfg, n_layers=32)
    assert len(specs) == 3 * 2 * (2 + 1)
    assert specs[0].kind == "random"
    assert {s.name for s in specs} >= {"both band p3-p97 L24-31", "attn random p5-p95 L0-31"}


def test_a_part_without_poles_is_rejected():
    with pytest.raises(ValueError, match="needs poles"):
        BenchmarkRunConfig(benchmarks=[{"kind": "winogrande"}], poles={"mlp": {"thresholds": "m"}})
