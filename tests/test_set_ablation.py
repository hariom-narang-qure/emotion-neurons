"""`SetAblation` replaces exactly the chosen units at exactly the chosen positions, and nothing else."""

import torch

from emotion_neurons.ablation import SetAblation, last_true_index
from emotion_neurons.pool import Block

BLOCK = Block("mlp", 0, 6)
UNITS = torch.tensor([1, 4])
VALUES = torch.tensor([10.0, 20.0])


def hooked(ablation: SetAblation, a: torch.Tensor) -> torch.Tensor:
    return ablation.replace(BLOCK)(None, (a,))[0]


def expected(a: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """`a` with the chosen units set to their values at `positions` (batch seq bool), by plain loops."""
    out = a.clone()
    for b in range(a.shape[0]):
        for s in range(a.shape[1]):
            if positions[b, s]:
                out[b, s, UNITS] = VALUES
    return out


def test_last_true_index_right_and_left_padding():
    right = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1], [1, 0, 0, 0]], dtype=torch.bool)
    left = torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]], dtype=torch.bool)
    assert last_true_index(right).tolist() == [2, 3, 0]
    assert last_true_index(left).tolist() == [3, 3]


def test_all_positions():
    a = torch.randn(2, 5, 6)
    ablation = SetAblation({BLOCK: UNITS}, {BLOCK: VALUES})
    assert torch.equal(hooked(ablation, a), expected(a, torch.ones(2, 5, dtype=torch.bool)))


def test_last_prompt_token_from_the_attention_mask():
    a = torch.randn(2, 5, 6)
    ablation = SetAblation({BLOCK: UNITS}, {BLOCK: VALUES}, at="last_prompt_token")
    ablation.tokens = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
    positions = torch.zeros(2, 5, dtype=torch.bool)
    positions[0, 2] = positions[1, 4] = True
    assert torch.equal(hooked(ablation, a), expected(a, positions))


def test_last_prompt_token_without_a_mask_is_the_last_column():
    a = torch.randn(2, 5, 6)
    ablation = SetAblation({BLOCK: UNITS}, {BLOCK: VALUES}, at="last_prompt_token")
    positions = torch.zeros(2, 5, dtype=torch.bool)
    positions[:, -1] = True
    assert torch.equal(hooked(ablation, a), expected(a, positions))


def test_last_prompt_token_leaves_cached_generation_steps_alone():
    a = torch.randn(2, 1, 6)
    ablation = SetAblation({BLOCK: UNITS}, {BLOCK: VALUES}, at="last_prompt_token")
    assert torch.equal(hooked(ablation, a), a)
