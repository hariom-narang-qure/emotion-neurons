"""The arms of a band-ablation sweep over writers: which units, which band, which layers, band or random.

- Part: `mlp` (MLP neurons), `attn` (attention writers) or `both` (the two together, in the same forward pass).
- Each arm ablates layers `start` to the last, in every writer of its part, with one `MeanAblation` per writer.
  - Band arms run for every part x band x start; random controls for every part x band x random start.
- Positions: every position, as in `goodfire-sweep-final`. Generation runs with a KV cache, so `SkipFirst` cannot apply.
"""

from collections.abc import Iterator
from typing import Literal

import torch
from pydantic import BaseModel

from .ablation import MeanAblation, Poles, StackedAblation, load_poles
from .config import PART_WRITERS, AttnWriter, BenchmarkRunConfig, MlpWriter, SweepPart, Writer, WriterKind

WRITERS: dict[WriterKind, Writer] = {"mlp": MlpWriter(), "attn": AttnWriter()}


class ArmSpec(BaseModel):
    part: SweepPart
    band: tuple[str, str]
    kind: Literal["band", "random"]
    start: int
    layers: list[int]

    @property
    def name(self) -> str:
        low, high = self.band
        return f"{self.part} {self.kind} {low}-{high} L{self.layers[0]}-{self.layers[-1]}"

    @property
    def slug(self) -> str:
        return self.name.replace(" ", "_")


def arm_specs(cfg: BenchmarkRunConfig, n_layers: int) -> list[ArmSpec]:
    """Random controls first: they are few, and they show at once whether the benchmarks can fall."""
    layers = lambda start: list(range(start, n_layers))  # noqa: E731
    sweep = cfg.sweep
    return [
        ArmSpec(part=part, band=band, kind=kind, start=start, layers=layers(start))
        for kind, starts in (("random", sweep.random_starts), ("band", sweep.starts))
        for part in sweep.parts
        for band in sweep.bands
        for start in starts
    ]


class PolesCache:
    """Each (writer, band) is loaded once and reused by every arm that needs it."""

    def __init__(self, cfg: BenchmarkRunConfig, device: torch.device):
        self.cfg = cfg
        self.device = device
        self.loaded: dict[tuple[WriterKind, str, str], Poles] = {}

    def get(self, writer: WriterKind, band: tuple[str, str]) -> Poles:
        key = (writer, *band)
        if key not in self.loaded:
            spec = self.cfg.poles[writer]
            self.loaded[key] = load_poles(spec.thresholds, band[0], band[1], self.device, spec.replacement)
        return self.loaded[key]


def arm_ablation(spec: ArmSpec, poles: PolesCache) -> StackedAblation:
    return StackedAblation(
        [
            MeanAblation(poles.get(writer, spec.band), spec.kind, spec.layers, writer=WRITERS[writer])
            for writer in PART_WRITERS[spec.part]
        ]
    )


def arms(cfg: BenchmarkRunConfig, n_layers: int, device: torch.device) -> Iterator[tuple[ArmSpec, StackedAblation]]:
    poles = PolesCache(cfg, device)
    for spec in arm_specs(cfg, n_layers):
        yield spec, arm_ablation(spec, poles)
