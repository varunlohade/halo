#!/usr/bin/env python
"""Inkling-2-Mini's message gate: the two eager oracles around the module's own projections are the upstream module,
and the closed-form gradients the kernel pairs compute term for term are autograd's, in fp64. The Triton bodies are
`tests/gpu/kernels/test_message_gate.py`'s."""

import pytest
import torch
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopMessageGate

from halo.kernels.message_gate import gate_input_eager, gate_mix_eager
from halo.models.families import inkling2 as inkling2_family
from tests.common.numerics import max_abs_rel_err

EPS = 1e-6
WIDTH = 48
# fp64 on both sides: ~100x their measured worst disagreement (1e-15), and far below a gradient missing a term (~0.1).
FP64_REL_TOL = 1e-13


def _gate_input_closed_form(
    hidden: torch.Tensor, message: torch.Tensor, eps: float, grad_out: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The input pair's gradient in torch, term for term: ``(d_hidden, d_message)``.

    With ``r = rsqrt(mean(x^2) + eps)`` and ``n = x * r``, ``dx = r * dn - x * r^3 * (x . dn) / H``."""
    width = hidden.shape[-1]
    grads = []
    for x, dn in zip((hidden, message), grad_out.split(width, dim=-1), strict=True):
        rstd = torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
        grads.append(rstd * dn - x * rstd**3 * (x * dn).sum(-1, keepdim=True) / width)
    return grads[0], grads[1]


def _gate_mix_closed_form(
    forget: torch.Tensor, gain: torch.Tensor, hidden: torch.Tensor, message: torch.Tensor, grad_out: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The mix pair's gradient in torch, term for term: ``(d_forget, d_gain, d_hidden, d_message)``."""
    tanh_forget, tanh_gain = torch.tanh(forget), torch.tanh(gain)
    d_forget = -grad_out * hidden * (1 - tanh_forget * tanh_forget)
    d_gain = grad_out * message * (1 - tanh_gain * tanh_gain)
    return d_forget, d_gain, grad_out * (1 - tanh_forget), grad_out * tanh_gain


def _states(dtype: torch.dtype, seed: int = 0) -> tuple[torch.Tensor, ...]:
    """``hidden`` and ``message`` at unlike scales, two gate logits spread from the tanh's linear range into its
    saturation, and an upstream gradient per output."""
    generator = torch.Generator().manual_seed(seed)

    def draw(*shape: int) -> torch.Tensor:
        return torch.randn(2, 7, *shape, generator=generator, dtype=torch.float64)

    hidden, message = draw(WIDTH) * 3, draw(WIDTH) * 0.2
    forget, gain = draw(WIDTH) * 2, draw(WIDTH) * 2
    return tuple(t.to(dtype) for t in (hidden, message, forget, gain, draw(2 * WIDTH), draw(WIDTH)))


def _gate() -> Inkling2LoopMessageGate:
    torch.manual_seed(0)
    return Inkling2LoopMessageGate(Inkling2LoopTextConfig(hidden_size=WIDTH, loop_gate_rank=8, rms_norm_eps=EPS))


def test_oracles_are_the_upstream_module():
    gate = _gate()
    hidden, message, *_ = _states(torch.float32)
    hidden_gate = gate.down_proj(gate_input_eager(hidden, message, EPS, torch.float32))
    oracle = gate_mix_eager(gate.forget_gate_proj(hidden_gate), gate.message_gate_proj(hidden_gate), hidden, message)
    upstream = inkling2_family.UPSTREAM_MESSAGE_GATE_FORWARD(gate, hidden, message)
    assert not torch.equal(upstream, hidden), "premise: the gates move the hidden states"
    assert max_abs_rel_err(oracle, upstream) < 1e-6


def test_gate_input_casts_once_to_the_projection_dtype():
    hidden, message, *_ = _states(torch.float32)
    fp32 = gate_input_eager(hidden, message, EPS, torch.float32)
    assert fp32.shape == (2, 7, 2 * WIDTH)
    assert torch.equal(gate_input_eager(hidden, message, EPS, torch.bfloat16), fp32.to(torch.bfloat16))
    # Each half has unit mean square, so the two halves stand at one scale whatever their inputs' scales.
    assert max_abs_rel_err(fp32.square().unflatten(-1, (2, WIDTH)).mean(-1), torch.ones(2, 7, 2)) < 1e-4


def test_input_closed_form_gradient_is_autograds():
    hidden, message, _, _, grad_in, _ = _states(torch.float64)
    leaves = [t.clone().requires_grad_(True) for t in (hidden, message)]
    normed = [x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS) for x in leaves]
    torch.cat(normed, dim=-1).backward(grad_in)
    closed = _gate_input_closed_form(hidden, message, EPS, grad_in)
    for actual, leaf in zip(closed, leaves, strict=True):
        assert ((actual - leaf.grad).abs().max() / leaf.grad.abs().max()).item() < FP64_REL_TOL
    # The check sees the norm's projection term: the scale alone misses by far more than the tolerance.
    rstd = torch.rsqrt(hidden.square().mean(-1, keepdim=True) + EPS)
    scale_only = rstd * grad_in[..., :WIDTH]
    assert ((scale_only - leaves[0].grad).abs().max() / leaves[0].grad.abs().max()).item() > 1e-2


def test_mix_closed_form_gradient_is_autograds():
    hidden, message, forget, gain, _, grad_out = _states(torch.float64)
    leaves = [t.clone().requires_grad_(True) for t in (forget, gain, hidden, message)]
    ((1 - torch.tanh(leaves[0])) * leaves[2] + torch.tanh(leaves[1]) * leaves[3]).backward(grad_out)
    closed = _gate_mix_closed_form(forget, gain, hidden, message, grad_out)
    for actual, leaf in zip(closed, leaves, strict=True):
        assert ((actual - leaf.grad).abs().max() / leaf.grad.abs().max()).item() < FP64_REL_TOL
    # The forget gate enters as ``1 - tanh``: a gradient with the gain's sign is twice its size away.
    assert ((-closed[0] - leaves[0].grad).abs().max() / leaves[0].grad.abs().max()).item() > 1.0


def test_mix_oracle_gradient_is_the_closed_form():
    hidden, message, forget, gain, _, grad_out = _states(torch.float32)
    leaves = [t.clone().requires_grad_(True) for t in (forget, gain, hidden, message)]
    gate_mix_eager(*leaves).backward(grad_out)
    closed = _gate_mix_closed_form(forget, gain, hidden, message, grad_out)
    for actual, leaf in zip(closed, leaves, strict=True):
        assert max_abs_rel_err(actual, leaf.grad) < 1e-5


def test_patch_keeps_cpu_on_the_eager_gate():
    inkling2_family.apply_inkling2_patches()
    assert Inkling2LoopMessageGate.forward is inkling2_family._message_gate_forward
    gate = _gate()
    hidden, message, *_ = _states(torch.float32)
    assert torch.equal(gate(hidden, message), inkling2_family.UPSTREAM_MESSAGE_GATE_FORWARD(gate, hidden, message))


def _fwd_bwd(forward, gate, hidden, message, grad_out):
    """``forward``'s output and the gradients of its states and of the gate's three projection weights."""
    gate.zero_grad(set_to_none=True)
    leaves = [t.clone().requires_grad_(True) for t in (hidden, message)]
    out = forward(gate, *leaves)
    out.backward(grad_out.to(out.dtype))
    weights = (gate.down_proj.weight, gate.forget_gate_proj.weight, gate.message_gate_proj.weight)
    return out.detach(), *(leaf.grad for leaf in leaves), *(weight.grad for weight in weights)


def test_patched_gate_trains_the_projection_weights_as_upstream():
    inkling2_family.apply_inkling2_patches()
    gate = _gate()
    hidden, message, _, _, _, grad_out = _states(torch.float32)
    patched = _fwd_bwd(Inkling2LoopMessageGate.forward, gate, hidden, message, grad_out)
    upstream = _fwd_bwd(inkling2_family.UPSTREAM_MESSAGE_GATE_FORWARD, gate, hidden, message, grad_out)
    for index, (actual, reference) in enumerate(zip(patched, upstream, strict=True)):
        assert reference.abs().max() > 0, f"premise: output {index} is not zero"
        assert torch.equal(actual, reference), f"output {index}"


def test_patched_gate_under_autocast_is_upstreams_forward():
    """Autocast hands upstream's tanh the projections' outputs at its dtype, which a path upcasting them first misses
    by a bf16 rounding."""
    inkling2_family.apply_inkling2_patches()
    gate = _gate()
    hidden, message, _, _, _, grad_out = _states(torch.float32)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        patched = _fwd_bwd(Inkling2LoopMessageGate.forward, gate, hidden, message, grad_out)
        upstream = _fwd_bwd(inkling2_family.UPSTREAM_MESSAGE_GATE_FORWARD, gate, hidden, message, grad_out)
    for index, (actual, reference) in enumerate(zip(patched, upstream, strict=True)):
        assert torch.equal(actual, reference), f"output {index}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
