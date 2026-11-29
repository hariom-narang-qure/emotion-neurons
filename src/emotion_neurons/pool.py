"""A pool of writer units over several layers, flattened into one index.

- A block is the units of one writer (MLP neurons or attention writers) in one layer.
- The flat index of unit u of block b is the width of the blocks before b, plus u.
- The block layout is saved next to an order (`direction_sets.py`), so a later run maps an order back to its units.
"""

from pathlib import Path
from typing import Literal, NamedTuple

import torch
from jaxtyping import Float, Int
from safetensors.torch import load_file
from torch import Tensor

from .config import AttnWriter, MlpWriter, Replacement, Writer

WriterKind = Literal["mlp", "attn"]
WRITER_KINDS: list[WriterKind] = ["mlp", "attn"]


class Block(NamedTuple):
    writer: WriterKind
    layer: int
    width: int


def writer_of(kind: WriterKind) -> Writer:
    return MlpWriter() if kind == "mlp" else AttnWriter()


def offsets(blocks: list[Block]) -> list[int]:
    starts = [0]
    for block in blocks:
        starts.append(starts[-1] + block.width)
    return starts


def split_by_block(flat: Int[Tensor, " k"], blocks: list[Block]) -> dict[Block, Int[Tensor, " k_block"]]:
    """The units of `flat` that fall in each block, as indices within that block. Empty blocks are left out."""
    starts = offsets(blocks)
    chosen = {}
    for block, start, stop in zip(blocks, starts, starts[1:]):
        inside = (flat >= start) & (flat < stop)
        if inside.any():
            chosen[block] = flat[inside] - start
    return chosen


def unit_name(index: int, blocks: list[Block]) -> dict[str, str | int]:
    starts = offsets(blocks)
    b = next(i for i, stop in enumerate(starts[1:]) if index < stop)
    return {"writer": blocks[b].writer, "layer": blocks[b].layer, "neuron": index - starts[b]}


def blocks_tensors(blocks: list[Block]) -> dict[str, Tensor]:
    return {
        "pool/writer": torch.tensor([WRITER_KINDS.index(b.writer) for b in blocks]),
        "pool/layer": torch.tensor([b.layer for b in blocks]),
        "pool/width": torch.tensor([b.width for b in blocks]),
    }


def stored_blocks(tensors: dict[str, Tensor]) -> list[Block] | None:
    """The layout saved by `blocks_tensors`; None for an orders file from before layouts were saved."""
    if "pool/layer" not in tensors:
        return None
    rows = zip(tensors["pool/writer"].tolist(), tensors["pool/layer"].tolist(), tensors["pool/width"].tolist())
    return [Block(WRITER_KINDS[w], layer, width) for w, layer, width in rows]


def replacement_path(replacement: Replacement, kind: WriterKind) -> Path:
    path = replacement.mlp if kind == "mlp" else replacement.attn
    assert path is not None, f"no poles file for {kind} writers in {replacement}"
    return path


def pool_replacement(replacement: Replacement, blocks: list[Block]) -> Float[Tensor, " unit"]:
    """The replacement value of every unit of the pool, from the poles.py file of each block's writer."""
    files = {kind: load_file(str(replacement_path(replacement, kind))) for kind in {b.writer for b in blocks}}
    rows = []
    for block in blocks:
        t = files[block.writer]
        row = t[replacement.value][t["layers"].tolist().index(block.layer)]
        assert len(row) == block.width, f"{block}: the poles file has {len(row)} units"
        rows.append(row)
    return torch.cat(rows)
