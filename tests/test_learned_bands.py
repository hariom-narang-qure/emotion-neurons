"""`BandGate`: the forward pass is the hard band ablation, and the threshold gradients are the rectangle-kernel closed
form of `learned_bands` (JumpReLU straight-through), checked against plain loops."""

import torch

from emotion_neurons.ablation import band_mask
from emotion_neurons.learned_bands import BandGate

torch.manual_seed(0)
BATCH, SEQ, NEURONS = 2, 7, 5


def gate_inputs():
    a = torch.randn(BATCH, SEQ, NEURONS).to(torch.bfloat16)
    low = torch.tensor([-0.5, -1.0, 0.2, -0.3, 0.4], requires_grad=True)
    high = torch.tensor([0.5, 1.0, 0.9, -0.4, 1.2], requires_grad=True)  # neuron 3 has low > high: never ablated
    replacement = torch.tensor([0.0, 0.1, 0.5, -0.35, 0.8])
    kernel_width = torch.tensor([0.4, 0.6, 0.3, 0.2, 0.5])
    return a, low, high, replacement, kernel_width


def test_forward_is_the_hard_band_ablation():
    a, low, high, replacement, kernel_width = gate_inputs()
    out, active = BandGate.apply(a, low, high, replacement, kernel_width)
    in_band = band_mask(a, low, high)
    assert torch.equal(out, torch.where(in_band, replacement.to(a.dtype), a))
    assert torch.equal(active, (~in_band).float())
    assert not in_band[..., 3].any()


def closed_form_threshold_grads(a, low, high, replacement, kernel_width, grad_out, grad_active):
    """dL/dlo and dL/dhi per neuron, one cell at a time."""
    grad_low, grad_high = torch.zeros(NEURONS), torch.zeros(NEURONS)
    for b in range(BATCH):
        for s in range(SEQ):
            for n in range(NEURONS):
                v, lo, hi, e = float(a[b, s, n]), float(low[n].detach()), float(high[n].detach()), float(kernel_width[n])
                dl_da_gate = float(grad_out[b, s, n]) * (v - float(replacement[n])) + float(grad_active[b, s, n])
                if abs(v - lo) < e / 2 and v < hi:
                    grad_low[n] += dl_da_gate / e
                if abs(v - hi) < e / 2 and v > lo:
                    grad_high[n] -= dl_da_gate / e
    return grad_low, grad_high


def test_threshold_gradients_match_the_closed_form():
    a, low, high, replacement, kernel_width = gate_inputs()
    out, active = BandGate.apply(a, low, high, replacement, kernel_width)
    grad_out = torch.randn(BATCH, SEQ, NEURONS).to(torch.bfloat16)
    grad_active = torch.randn(BATCH, SEQ, NEURONS)
    torch.autograd.backward([out, active], [grad_out, grad_active])
    expected_low, expected_high = closed_form_threshold_grads(a, low, high, replacement, kernel_width, grad_out, grad_active)
    assert expected_low.count_nonzero() > 0 and expected_high.count_nonzero() > 0, "no cell fell inside a kernel"
    assert torch.allclose(low.grad, expected_low, atol=1e-5)
    assert torch.allclose(high.grad, expected_high, atol=1e-5)


def test_value_gradient_passes_only_where_the_value_stays():
    a, low, high, replacement, kernel_width = gate_inputs()
    a.requires_grad_(True)
    out, _ = BandGate.apply(a, low, high, replacement, kernel_width)
    out.float().sum().backward()
    assert torch.equal(a.grad, (~band_mask(a, low, high)).to(a.dtype))
