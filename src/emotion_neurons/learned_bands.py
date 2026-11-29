"""Band thresholds per neuron, learned by gradient descent on a frozen model.

- A fixed percentile band (`poles`) gives every neuron the same active share. Here each neuron gets its own `lo` and `hi`.
- Loss per batch: KL(intact || ablated) per read position, plus `sparsity_weight` times the active share.
  - Active share: the fraction of (token, neuron) cells outside their band, over real tokens of the trained layers.
  - One weight gives one point of the frontier of active share against KL.
- Forward pass: the hard band test of `ablation.band_mask`, so a trained band scores the same in `scripts/ablation.py`.
- Backward pass: the band test is a step, so `lo` and `hi` get the JumpReLU straight-through estimate.
  - With `A = 1 - H(a - lo) * H(hi - a)` and `out = c + (a - c) * A`:
    `dA/dlo = +K((a - lo) / e) / e` where `a < hi`, and `dA/dhi = -K((a - hi) / e) / e` where `a > lo`.
  - `K` is a rectangle of width 1. `e` is `eps` times the neuron's start width, so it fits every neuron's scale.
  - The value `a` gets the gradient of the hard gate: `A`.
- Parameters are offsets in units of the start width: `lo = start_low + width * d_lo`, `hi = start_high + width * d_hi`.
- The replacement `c` is fixed per neuron (the median). `lo >= hi` means the neuron is never ablated.
- The model has no trainable weights, so the graph starts at the first trained layer.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F
from jaxtyping import Bool, Float
from pydantic import BaseModel
from safetensors.torch import save_file
from torch import Tensor, nn
from transformers import PreTrainedModel

from .ablation import Neurons, Poles, ReadBatch, band_mask, next_token_log_probs
from .config import BandTraining, MlpWriter
from .models import ModelAdapter, writer_projection
from .models.qwen3 import hooks

PerNeuron = Float[Tensor, " neuron"]
PerLayerNeuron = Float[Tensor, "layer neuron"]

MIN_WIDTH = 1e-6
"""A neuron with a constant value has a start width of 0; the kernel divides by the width."""


class BandGate(torch.autograd.Function):
    """(`out`, `active`): the band ablation of `a`, and 1.0 where the value stays."""

    @staticmethod
    def forward(ctx, a: Neurons, low: PerNeuron, high: PerNeuron, replacement: PerNeuron, kernel_width: PerNeuron):
        in_band = band_mask(a, low, high)
        ctx.save_for_backward(a, low, high, replacement, kernel_width)
        return torch.where(in_band, replacement.to(a.dtype), a), (~in_band).float()

    @staticmethod
    def backward(ctx, grad_out: Neurons, grad_active: Neurons):
        a, low, high, replacement, kernel_width = ctx.saved_tensors
        value = a.float()
        active = ~band_mask(a, low, high)
        grad_gate = grad_out.float() * (value - replacement) + grad_active
        near_low = ((value - low).abs() < kernel_width / 2) & (value < high)
        near_high = ((value - high).abs() < kernel_width / 2) & (value > low)
        grad_low = (grad_gate * near_low).sum((0, 1)) / kernel_width
        grad_high = -(grad_gate * near_high).sum((0, 1)) / kernel_width
        return grad_out * active, grad_low, grad_high, None, None


class LearnedBands(nn.Module):
    """The trainable thresholds of `layers`, started at the band of `poles`."""

    def __init__(self, poles: Poles, layers: list[int], eps: float):
        super().__init__()
        rows = [poles.row(layer) for layer in layers]
        self.layers = layers
        self.register_buffer("start_low", poles.low[rows].float().clone())
        self.register_buffer("start_high", poles.high[rows].float().clone())
        self.register_buffer("replacement", poles.replacement[rows].float().clone())
        self.register_buffer("width", (self.start_high - self.start_low).clamp(min=MIN_WIDTH))
        self.eps = eps
        self.d_lo = nn.Parameter(torch.zeros_like(self.start_low))
        self.d_hi = nn.Parameter(torch.zeros_like(self.start_high))

    def low(self) -> PerLayerNeuron:
        return self.start_low + self.width * self.d_lo

    def high(self) -> PerLayerNeuron:
        return self.start_high + self.width * self.d_hi

    def gate(self, a: Neurons, row: int) -> tuple[Neurons, Neurons]:
        return BandGate.apply(a, self.low()[row], self.high()[row], self.replacement[row], self.eps * self.width[row])


class ActiveCount:
    """The active cells of one training pass, at real tokens, with the gate's gradient."""

    def __init__(self, tokens: Bool[Tensor, "batch seq"]):
        self.tokens = tokens
        self.active: Float[Tensor, ""] | float = 0.0
        self.cells = 0

    def add(self, active: Neurons) -> None:
        self.active = self.active + (active * self.tokens[..., None]).sum()
        self.cells += int(self.tokens.sum()) * active.shape[-1]

    def share(self) -> Float[Tensor, ""]:
        return self.active / self.cells


@contextmanager
def gated(model: PreTrainedModel, adapter: ModelAdapter, bands: LearnedBands, count: ActiveCount) -> Iterator[None]:
    def hook(row: int):
        def replace(_module, args):
            out, active = bands.gate(args[0], row)
            count.add(active)
            return (out,)

        return replace

    handles = [
        writer_projection(adapter, model, MlpWriter(), layer).register_forward_pre_hook(hook(row))
        for row, layer in enumerate(bands.layers)
    ]
    with hooks(handles):
        yield


class Step(BaseModel):
    step: int
    positions: int
    kl: float
    active_share: float
    loss: float


def batch_loss(
    model: PreTrainedModel, adapter: ModelAdapter, bands: LearnedBands, batch: ReadBatch, sparsity_weight: float
) -> tuple[Float[Tensor, ""], Float[Tensor, ""], Float[Tensor, ""]]:
    """(loss, KL per read position, active share)."""
    with torch.no_grad():
        intact = next_token_log_probs(model, batch)
    count = ActiveCount(batch.attention_mask.bool())
    with gated(model, adapter, bands, count):
        ablated = next_token_log_probs(model, batch)
    kl = F.kl_div(ablated, intact, log_target=True, reduction="sum") / len(intact)
    share = count.share()
    return kl + sparsity_weight * share, kl, share


def train(
    model: PreTrainedModel, adapter: ModelAdapter, bands: LearnedBands, batches: list[ReadBatch], cfg: BandTraining
) -> list[Step]:
    model.requires_grad_(False)
    optimizer = torch.optim.Adam(bands.parameters(), lr=cfg.lr)
    steps = []
    for epoch in range(cfg.epochs):
        for batch in batches:
            loss, kl, share = batch_loss(model, adapter, bands, batch, cfg.sparsity_weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            steps.append(
                Step(
                    step=len(steps),
                    positions=int(batch.read.sum()),
                    kl=float(kl),
                    active_share=float(share),
                    loss=float(loss),
                )
            )
            if steps[-1].step % cfg.log_every == 0:
                print(f"[train] epoch {epoch} step {steps[-1].step}: kl {kl:.4f}, active {share:.4f}, loss {loss:.4f}")
    return steps


class LayerBands(BaseModel):
    """How the trained thresholds of one layer moved, in units of each neuron's start width."""

    layer: int
    never_ablated: int
    """Neurons with `lo >= hi`."""
    low_offset_quantiles: dict[str, float]
    high_offset_quantiles: dict[str, float]
    """Positive `d_lo` narrows the band from below; positive `d_hi` widens it above."""


SUMMARY_QUANTILES = [0.01, 0.1, 0.5, 0.9, 0.99]


def offset_quantiles(offsets: PerNeuron) -> dict[str, float]:
    values = offsets.float().quantile(torch.tensor(SUMMARY_QUANTILES, device=offsets.device))
    return {f"p{round(q * 100):g}": float(v) for q, v in zip(SUMMARY_QUANTILES, values)}


@torch.no_grad()
def summary(bands: LearnedBands) -> list[LayerBands]:
    never = bands.low() >= bands.high()
    return [
        LayerBands(
            layer=layer,
            never_ablated=int(never[row].sum()),
            low_offset_quantiles=offset_quantiles(bands.d_lo[row]),
            high_offset_quantiles=offset_quantiles(bands.d_hi[row]),
        )
        for row, layer in enumerate(bands.layers)
    ]


@torch.no_grad()
def save_thresholds(bands: LearnedBands, path: Path) -> None:
    """In the format of a poles run, so `ablation.load_poles` reads `lo`, `hi` and `replacement` from it."""
    tensors = {
        "layers": torch.tensor(bands.layers),
        "lo": bands.low(),
        "hi": bands.high(),
        "replacement": bands.replacement,
        "start_lo": bands.start_low,
        "start_hi": bands.start_high,
    }
    save_file({name: t.detach().cpu().contiguous() for name, t in tensors.items()}, str(path))
