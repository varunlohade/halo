#!/usr/bin/env python
"""Inkling 2's attention output gate: the eager oracle is upstream's forward between its two linears, the closed-form
gradient the kernel pair computes term for term is autograd's in fp64 and, rounded where the kernel rounds, upstream's
bit for bit, and the family's patched ``GatedOutputProjection`` trains both linears and both inputs as upstream. The
Triton bodies are `tests/gpu/kernels/test_output_gate.py`'s."""

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

from halo.kernels.output_gate import fused_output_gate, output_gate_closed_form, output_gate_eager
from halo.models.families import inkling2 as inkling2_family

HIDDEN, HEADS, HEAD_DIM = 48, 3, 20
WIDTH = HEADS * HEAD_DIM
# fp64 on both sides: far above their rounding (1e-16), far below a gradient missing a factor (~0.1).
FP64_REL_TOL = 1e-13
CLASSES = pytest.mark.parametrize(
    "cls, config_cls",
    [
        (inkling2_modeling.Inkling2GatedOutputProjection, Inkling2TextConfig),
        (inkling2_loop_modeling.Inkling2LoopGatedOutputProjection, Inkling2LoopTextConfig),
    ],
    ids=["inkling2", "inkling2_loop"],
)


@pytest.fixture(autouse=True)
def _patched():
    inkling2_family.apply_inkling2_patches()


def _states(dtype: torch.dtype, seed: int = 0, width: int = WIDTH) -> tuple[torch.Tensor, ...]:
    """An attention output, gate logits spread from the sigmoid's linear range into its saturation, the layer's input
    and an upstream gradient of the gated output."""
    generator = torch.Generator().manual_seed(seed)

    def draw(size: int) -> torch.Tensor:
        return torch.randn(2, 7, size, generator=generator, dtype=torch.float64)

    return tuple(t.to(dtype) for t in (draw(width), draw(width) * 4, draw(HIDDEN), draw(width)))


def _projection(cls, config_cls, dtype):
    torch.manual_seed(0)
    return cls(config_cls(hidden_size=HIDDEN), HEADS, HEAD_DIM).to(dtype)


def test_closed_form_gradient_is_autograds():
    attn_output, logits, _, grad = _states(torch.float64)
    leaves = [t.clone().requires_grad_(True) for t in (attn_output, logits)]
    (leaves[0] * torch.sigmoid(leaves[1])).backward(grad)
    closed = output_gate_closed_form(attn_output, logits, grad)
    for actual, leaf in zip(closed, leaves, strict=True):
        assert ((actual - leaf.grad).abs().max() / leaf.grad.abs().max()).item() < FP64_REL_TOL
    # The check sees the sigmoid's slope: the logits' gradient without its ``1 - s`` misses by far more.
    unsloped = grad * attn_output * torch.sigmoid(logits)
    assert ((unsloped - leaves[1].grad).abs().max() / leaves[1].grad.abs().max()).item() > 1e-2


@pytest.mark.parametrize("attn_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("logits_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("width", [WIDTH, 5])
def test_closed_form_in_fp32_rounds_to_upstreams_gradients_bit_for_bit(attn_dtype, logits_dtype, width):
    """Each gradient is computed in fp32 and rounded once, to its input's dtype, as the kernel does."""
    attn_output, logits, _, grad = _states(torch.float64, width=width)
    leaves = [attn_output.to(attn_dtype).requires_grad_(True), logits.to(logits_dtype).requires_grad_(True)]
    out = output_gate_eager(*leaves)
    assert out.dtype == attn_dtype
    grad = grad.to(attn_dtype)
    out.backward(grad)
    closed = output_gate_closed_form(*(leaf.detach().float() for leaf in leaves), grad.float())
    for actual, leaf in zip(closed, leaves, strict=True):
        assert torch.equal(actual.to(leaf.dtype), leaf.grad)


class _ClosedFormGate(torch.autograd.Function):
    """The kernel pair's contract in torch, on CPU: inputs read in fp32, one rounding, only the gradients needed."""

    @staticmethod
    def forward(ctx, attn_output, logits):
        ctx.save_for_backward(attn_output, logits)
        return output_gate_eager(attn_output, logits)

    @staticmethod
    def backward(ctx, grad_out):
        saved = ctx.saved_tensors
        grads = output_gate_closed_form(*(t.float() for t in saved), grad_out.float())
        return tuple(
            grad.to(t.dtype) if need else None
            for grad, t, need in zip(grads, saved, ctx.needs_input_grad, strict=True)
        )


def _fwd_bwd(forward, projection, attn_output, hidden_states):
    """The output and the gradients of both inputs and both weights, each None where it takes none."""
    projection.zero_grad(set_to_none=True)
    leaves = [t.detach().requires_grad_(t.requires_grad) for t in (attn_output, hidden_states)]
    out = forward(projection, *leaves)
    generator = torch.Generator().manual_seed(9)
    out.backward(torch.randn(out.shape, generator=generator).to(out.dtype))
    return out.detach(), *(t.grad for t in (*leaves, projection.gate_proj.weight, projection.linear.weight))


# (attention output, hidden states, gate_proj weight, linear weight) gradients: a full fine-tune, a LoRA run's frozen
# weights, and a layer whose gate logits or attention output take no gradient.
@pytest.mark.parametrize(
    "trained",
    [(True, True, True, True), (True, True, False, False), (True, False, False, False), (False, True, False, True)],
    ids=["full", "lora", "attn_only", "logits_only"],
)
@pytest.mark.parametrize("strided", [False, True], ids=["contiguous", "strided"])
@pytest.mark.parametrize("n", [0, 1, 7])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@CLASSES
def test_patched_projection_matches_upstream_bit_for_bit(monkeypatch, cls, config_cls, dtype, n, strided, trained):
    calls = []

    def fused(attn_output, logits):
        calls.append((attn_output.dtype, logits.dtype))
        return _ClosedFormGate.apply(attn_output, logits)

    monkeypatch.setattr(inkling2_family, "fused_output_gate", fused)
    monkeypatch.setattr(inkling2_family, "_takes_fused_output_gate", lambda attn_output: True)
    projection = _projection(cls, config_cls, dtype)
    attn_output, _, hidden_states, _ = _states(dtype)
    attn_output, hidden_states = attn_output[:, :n], hidden_states[:, :n]
    if strided:
        attn_output = attn_output.transpose(1, 2).contiguous().transpose(1, 2)
    attn_output.requires_grad_(trained[0])
    hidden_states.requires_grad_(trained[1])
    projection.gate_proj.weight.requires_grad_(trained[2])
    projection.linear.weight.requires_grad_(trained[3])
    patched = _fwd_bwd(cls.forward, projection, attn_output, hidden_states)
    assert calls == [(dtype, dtype)], "the patched forward did not take one fused call"
    upstream = _fwd_bwd(
        inkling2_family.UPSTREAM_GATED_OUTPUT_PROJECTION_FORWARD, projection, attn_output, hidden_states
    )
    for index, (actual, reference) in enumerate(zip(patched, upstream, strict=True)):
        assert (reference is not None) == (index == 0 or trained[index - 1]), f"premise: output {index}"
        if reference is None:
            assert actual is None, f"output {index}"
            continue
        if n:
            assert reference.abs().max() > 0, f"premise: output {index} is not zero"
        assert actual.dtype == reference.dtype and torch.equal(actual, reference), f"output {index}"


@CLASSES
def test_patch_keeps_cpu_and_autocast_on_upstream(monkeypatch, cls, config_cls):
    def no_kernel(*arguments):
        raise AssertionError("the projection took the kernel pair")

    monkeypatch.setattr(inkling2_family, "fused_output_gate", no_kernel)
    projection = _projection(cls, config_cls, torch.float32)
    attn_output, _, hidden_states, _ = _states(torch.float32)
    upstream = inkling2_family.UPSTREAM_GATED_OUTPUT_PROJECTION_FORWARD
    assert torch.equal(projection(attn_output, hidden_states), upstream(projection, attn_output, hidden_states))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert torch.equal(projection(attn_output, hidden_states), upstream(projection, attn_output, hidden_states))


def test_the_kernels_take_cuda_states_with_the_knob_on_and_autocast_off(monkeypatch):
    class _CudaStates:
        is_cuda, device = True, torch.device("cuda", 0)

    takes = inkling2_family._takes_fused_output_gate
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda device_type: False)
    assert takes(_CudaStates())
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda device_type: device_type == "cuda")
    assert not takes(_CudaStates())
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda device_type: False)
    monkeypatch.setattr(inkling2_family, "fused_output_gate_enabled", lambda: False)
    assert not takes(_CudaStates())


def test_unlike_shapes_are_refused():
    with pytest.raises(ValueError, match="must match"):
        fused_output_gate(torch.zeros(2, 4), torch.zeros(2, 1))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
