"""GSM8K by greedy generation, scored as lm-eval's `gsm8k` task scores it.

- Prompt: `shots` solved train problems, then the test question, each as `Question: ...\\nAnswer: ...\\n\\n`.
  - The shots are drawn once with the config's seed and shared by every item. lm-eval draws them per item.
- Generation stops at `Question:`, `</s>`, `<|im_end|>`, the model's end-of-text token, or `max_new_tokens`.
- `strict`: the number after `#### `. `flexible`: the last number in the reply.
  - Both ignore commas, dollar signs and a trailing full stop, in the reply and in the target.
- Batches are left padded for generation; position ids follow the attention mask, so padding does not shift a row.
"""

import random
import re

import torch
from jaxtyping import Int
from torch import Tensor
from transformers import PreTrainedModel, PreTrainedTokenizerBase, StoppingCriteria, StoppingCriteriaList

from ..config import Gsm8k
from . import ItemScores
from .multiple_choice import encode, subsample

STOP_STRINGS = ["Question:", "</s>", "<|im_end|>"]
STRICT = re.compile(r"#### (\-?[0-9\.\,]+)")
FLEXIBLE = re.compile(r"(-?[$0-9.,]{2,})|(-?[0-9]+)")


def normalize(number: str) -> str:
    return re.sub(r"\.$", "", number.replace(",", "").replace("$", "").strip())


def target(answer: str) -> str:
    return normalize(answer.split("####")[-1])


def strict_answer(reply: str) -> str | None:
    match = STRICT.search(reply)
    return normalize(match.group(1)) if match else None


def flexible_answer(reply: str) -> str | None:
    matches = FLEXIBLE.findall(reply)
    return normalize(next(g for g in matches[-1] if g)) if matches else None


def cut_at_stop(reply: str) -> str:
    cuts = [reply.index(s) for s in STOP_STRINGS if s in reply]
    return reply[: min(cuts)] if cuts else reply


def few_shot_prefix(train: list[dict], shots: int, seed: int) -> str:
    examples = random.Random(seed).sample(train, shots)
    return "".join(f"Question: {e['question']}\nAnswer: {e['answer']}\n\n" for e in examples)


def left_padded(rows: list[list[int]], pad_id: int) -> tuple[Int[Tensor, "batch seq"], Int[Tensor, "batch seq"]]:
    width = max(len(r) for r in rows)
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for j, r in enumerate(rows):
        ids[j, width - len(r) :] = torch.tensor(r)
        mask[j, width - len(r) :] = 1
    return ids, mask


class StopOnStrings(StoppingCriteria):
    """Per row: done once the tail of its generated text holds a stop string."""

    def __init__(self, tokenizer: PreTrainedTokenizerBase, prompt_width: int, tail_tokens: int = 12):
        self.tokenizer = tokenizer
        self.prompt_width = prompt_width
        self.tail_tokens = tail_tokens

    def __call__(self, input_ids: Int[Tensor, "batch seq"], scores: Tensor, **kwargs) -> torch.BoolTensor:
        tails = [self.tokenizer.decode(row[self.prompt_width :][-self.tail_tokens :].tolist()) for row in input_ids]
        return torch.tensor([any(s in t for s in STOP_STRINGS) for t in tails], device=input_ids.device)


def end_token_ids(tokenizer: PreTrainedTokenizerBase) -> list[int]:
    return sorted({t for t in (tokenizer.eos_token_id, tokenizer.pad_token_id) if t is not None})


@torch.no_grad()
def greedy_replies(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, prompts: list[list[int]], max_new_tokens: int, batch_size: int
) -> list[str]:
    """Rows are batched longest first; replies come back in prompt order, cut at the first stop string."""
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    replies = [""] * len(prompts)
    for start in range(0, len(order), batch_size):
        chunk = order[start : start + batch_size]
        ids, mask = left_padded([prompts[i] for i in chunk], tokenizer.pad_token_id)
        out = model.generate(
            input_ids=ids.to(model.device),
            attention_mask=mask.to(model.device),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=end_token_ids(tokenizer),
            stopping_criteria=StoppingCriteriaList([StopOnStrings(tokenizer, ids.shape[1])]),
        )
        for i, row in zip(chunk, out[:, ids.shape[1] :]):
            kept = [t for t in row.tolist() if t not in end_token_ids(tokenizer)]
            replies[i] = cut_at_stop(tokenizer.decode(kept))
    return replies


class Gsm8kBenchmark:
    name = "gsm8k"

    def __init__(self, cfg: Gsm8k):
        self.cfg = cfg
        self.targets: list[str] = []
        self.prompts: list[list[int]] = []

    def prepare(self, tokenizer: PreTrainedTokenizerBase) -> None:
        from datasets import load_dataset

        train = list(load_dataset("openai/gsm8k", "main", split="train"))
        test = subsample(list(load_dataset("openai/gsm8k", "main", split="test")), self.cfg.n_items, self.cfg.seed)
        prefix = few_shot_prefix(train, self.cfg.shots, self.cfg.seed)
        self.targets = [target(row["answer"]) for row in test]
        self.prompts = [encode(tokenizer, f"{prefix}Question: {row['question']}\nAnswer:") for row in test]
        print(f"[gsm8k] {len(test)} items, prompts up to {max(len(p) for p in self.prompts)} tokens")

    def evaluate(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase) -> ItemScores:
        replies = greedy_replies(model, tokenizer, self.prompts, self.cfg.max_new_tokens, self.cfg.batch_size)
        return ItemScores(
            metrics={
                "strict": [strict_answer(r) == t for r, t in zip(replies, self.targets)],
                "flexible": [flexible_answer(r) == t for r, t in zip(replies, self.targets)],
            },
            samples=replies,
        )
