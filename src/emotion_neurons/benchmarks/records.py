"""What a benchmark run saves per arm: per-item correctness, and the paired change against the intact model.

- Items are stored as one character per item (1 correct, 0 wrong), so an arm's file stays small and diffable.
- Changes are computed when the arm is recorded, from the intact record's items (`stats.paired_change`).
"""

import json
import time
from pathlib import Path

from pydantic import BaseModel
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from ..sweep import ArmSpec
from . import Benchmark, ItemScores
from .stats import Change, paired_change

Scores = dict[str, tuple[ItemScores, float]]
"""Per benchmark: its item scores and the seconds it took."""


class BenchmarkRecord(BaseModel):
    seconds: float
    items: dict[str, str]
    """Per metric, one character per item."""
    changes: dict[str, Change] = {}
    """Per metric, against the intact model on the same items. Empty for the intact record."""


class ArmRecord(BaseModel):
    arm: ArmSpec | None
    """None for the intact model."""
    name: str
    benchmarks: dict[str, BenchmarkRecord]


def as_bits(values: list[bool]) -> str:
    return "".join("1" if v else "0" for v in values)


def from_bits(bits: str) -> list[bool]:
    return [c == "1" for c in bits]


def run_benchmarks(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, benches: list[Benchmark]) -> Scores:
    out = {}
    for bench in benches:
        t0 = time.time()
        out[bench.name] = (bench.evaluate(model, tokenizer), time.time() - t0)
    return out


def changes_against(intact: BenchmarkRecord, scores: ItemScores) -> dict[str, Change]:
    return {m: paired_change(from_bits(intact.items[m]), v) for m, v in scores.metrics.items()}


def arm_record(name: str, arm: ArmSpec | None, scores: Scores, intact: ArmRecord | None) -> ArmRecord:
    benchmarks = {
        bench: BenchmarkRecord(
            seconds=seconds,
            items={m: as_bits(v) for m, v in s.metrics.items()},
            changes=changes_against(intact.benchmarks[bench], s) if intact else {},
        )
        for bench, (s, seconds) in scores.items()
    }
    return ArmRecord(arm=arm, name=name, benchmarks=benchmarks)


def save_replies(run_dir: Path, slug: str, scores: Scores) -> None:
    replies = {b: s.samples for b, (s, _) in scores.items() if s.samples}
    if replies:
        (run_dir / "replies").mkdir(parents=True, exist_ok=True)
        (run_dir / "replies" / f"{slug}.json").write_text(json.dumps(replies, indent=1))


def summary_lines(r: ArmRecord) -> list[str]:
    lines = []
    for bench, b in r.benchmarks.items():
        if b.changes:
            text = ", ".join(f"{m} {c.ablated:.1f} ({c.change:+.1f} ± {1.96 * c.sem:.1f})" for m, c in b.changes.items())
        else:
            text = ", ".join(f"{m} {100 * sum(from_bits(v)) / len(v):.1f}" for m, v in b.items.items())
        lines.append(f"[{r.name}] {bench}: {text}; {b.seconds:.0f}s")
    return lines
