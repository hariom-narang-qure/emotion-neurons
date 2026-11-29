"""Multiple-choice benchmarks scored by log-likelihood, as lm-eval does.

- An item is a list of options, each a (context, continuation) pair. The model scores each continuation's tokens.
  - Most benchmarks share the context and vary the continuation; WinoGrande varies the context instead.
- `acc`: the option with the highest summed log-probability is the answer.
- `acc_norm`: the same, divided by the continuation's length in characters (lm-eval's byte-length normalization).
"""

import random
from collections.abc import Callable
from typing import NamedTuple

import torch
from jaxtyping import Float
from pydantic import BaseModel
from torch import Tensor
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from ..ablation import ReadBatch
from ..capture.batch import padded
from ..config import BenchmarkSample
from . import ItemScores


class Option(NamedTuple):
    context: str
    continuation: str


class MCItem(BaseModel):
    options: list[Option]
    answer: int


class TokenizedOption(NamedTuple):
    context: list[int]
    continuation: list[int]


def encode(tokenizer: PreTrainedTokenizerBase, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def tokenize_option(tokenizer: PreTrainedTokenizerBase, option: Option) -> TokenizedOption:
    """Context and continuation are encoded apart, so the scored tokens are exactly the continuation's."""
    tokens = TokenizedOption(encode(tokenizer, option.context), encode(tokenizer, option.continuation))
    assert tokens.context and tokens.continuation, f"empty context or continuation: {option}"
    return tokens


def subsample[T](items: list[T], n_items: int | None, seed: int) -> list[T]:
    """A fixed random subset, kept in the dataset's order."""
    if n_items is None or n_items >= len(items):
        return items
    keep = sorted(random.Random(seed).sample(range(len(items)), n_items))
    return [items[i] for i in keep]


def continuation_batch(rows: list[TokenizedOption], pad_id: int, device: torch.device) -> ReadBatch:
    """Read the positions that predict a continuation token: position p predicts token p + 1."""
    ids, mask = padded([r.context + r.continuation for r in rows], pad_id)
    read = torch.zeros_like(mask, dtype=torch.bool)
    for j, r in enumerate(rows):
        read[j, len(r.context) - 1 : len(r.context) + len(r.continuation) - 1] = True
    return ReadBatch(ids.to(device), mask.to(device), read.to(device))


def summed_continuation_log_probs(model: PreTrainedModel, batch: ReadBatch) -> Float[Tensor, " row"]:
    logits = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask, use_cache=False).logits
    log_probs = logits[batch.read].float().log_softmax(-1)
    targets = batch.input_ids.roll(-1, dims=1)[batch.read]
    token_log_probs = log_probs.gather(-1, targets[:, None])[:, 0]
    row_of_token = torch.arange(len(batch.read), device=batch.read.device)[:, None].expand_as(batch.read)[batch.read]
    return torch.zeros(len(batch.read), device=logits.device).index_add_(0, row_of_token, token_log_probs)


@torch.no_grad()
def continuation_log_probs(model: PreTrainedModel, rows: list[TokenizedOption], pad_id: int, batch_size: int) -> list[float]:
    """Summed log-probability of each row's continuation. Rows are batched longest first, to waste little padding."""
    order = sorted(range(len(rows)), key=lambda i: -len(rows[i].context) - len(rows[i].continuation))
    scores = [0.0] * len(rows)
    for start in range(0, len(order), batch_size):
        chunk = order[start : start + batch_size]
        batch = continuation_batch([rows[i] for i in chunk], pad_id, model.device)
        for i, score in zip(chunk, summed_continuation_log_probs(model, batch).tolist()):
            scores[i] = score
    return scores


def argmax(values: list[float]) -> int:
    return max(range(len(values)), key=values.__getitem__)


class MultipleChoice:
    """One multiple-choice benchmark: its items come from `load`, subsampled by `sample`."""

    def __init__(self, name: str, load: Callable[[], list[MCItem]], sample: BenchmarkSample, normalized: bool = True):
        self.name = name
        self.load = load
        self.sample = sample
        self.normalized = normalized
        self.items: list[MCItem] = []
        self.rows: list[TokenizedOption] = []

    def prepare(self, tokenizer: PreTrainedTokenizerBase) -> None:
        self.items = subsample(self.load(), self.sample.n_items, self.sample.seed)
        self.rows = [tokenize_option(tokenizer, o) for item in self.items for o in item.options]
        print(f"[{self.name}] {len(self.items)} items, {len(self.rows)} options")

    def evaluate(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase) -> ItemScores:
        flat = continuation_log_probs(model, self.rows, tokenizer.pad_token_id, self.sample.batch_size)
        acc, acc_norm, start = [], [], 0
        for item in self.items:
            scores = flat[start : start + len(item.options)]
            start += len(item.options)
            per_char = [s / len(o.continuation) for s, o in zip(scores, item.options)]
            acc.append(argmax(scores) == item.answer)
            acc_norm.append(argmax(per_char) == item.answer)
        metrics = {"acc": acc, "acc_norm": acc_norm} if self.normalized else {"acc": acc}
        return ItemScores(metrics=metrics)
