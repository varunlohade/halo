#!/usr/bin/env python
"""Inkling 2's short convolutions: the eager oracles the kernel pairs compute are the upstream modules (and, on a packed
row, upstream run on each document alone), outputs and every input and weight gradient, and the closed-form gradients
the kernels compute term for term are autograd's, in fp64. The Triton bodies are
`tests/gpu/kernels/test_short_convolution.py`'s."""

from unittest.mock import patch

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
from transformers.models.inkling2.modeling_inkling2 import (
    Inkling2DynamicShortConvolution,
    Inkling2ShortConvolution,
)

from halo.kernels.short_convolution import (
    dynamic_short_convolution_closed_form,
    dynamic_short_convolution_eager,
    short_convolution_closed_form,
    short_convolution_eager,
)
from halo.models.families import inkling2 as inkling2_family
from tests.common.numerics import max_abs_rel_err

KERNEL_SIZE = 4
# An odd width, and three heads of an odd head width.
WIDTH = 51
HEADS = 3
INPUT_WIDTH = 24
# Three documents on one packed row: one shorter than the taps, one of a single token.
DOCUMENTS = (2, 1, 14)
# fp64 on both sides: ~100x their measured worst disagreement (1e-15), and far below a gradient missing a term (~0.1).
FP64_REL_TOL = 1e-13


def _static(dtype=torch.float32) -> Inkling2ShortConvolution:
    torch.manual_seed(0)
    module = Inkling2ShortConvolution(WIDTH, KERNEL_SIZE, layer_idx=0, conv_idx=0)
    return module.to(dtype)


def _dynamic(dtype=torch.float32) -> Inkling2DynamicShortConvolution:
    torch.manual_seed(0)
    module = Inkling2DynamicShortConvolution(WIDTH, INPUT_WIDTH, HEADS, KERNEL_SIZE, layer_idx=0, conv_idx=0)
    with torch.no_grad():
        module.static_weight.normal_()
    return module.to(dtype)


def _positions() -> torch.Tensor:
    return torch.cat([torch.arange(n) for n in DOCUMENTS])[None]


def _states(batch, seq_len, dtype=torch.float32, seed=0, strided=False):
    """States at unlike scales per channel (a strided slice of a wider tensor when ``strided``), a dynamic input, a
    padding mask with zeros mid-row and an upstream gradient."""
    generator = torch.Generator().manual_seed(seed)
    wide = torch.randn(batch, seq_len, 2 * WIDTH, generator=generator, dtype=torch.float64) * 2
    hidden = wide[..., 1 : WIDTH + 1] if strided else wide[..., :WIDTH].contiguous()
    dynamic_input = torch.randn(batch, seq_len, INPUT_WIDTH, generator=generator, dtype=torch.float64)
    mask = torch.rand(batch, seq_len, generator=generator) > 0.2
    grad = torch.randn(batch, seq_len, WIDTH, generator=generator, dtype=torch.float64)
    return hidden.to(dtype), dynamic_input.to(dtype), mask, grad.to(dtype)


def _static_fwd_bwd(forward, module, hidden, grad, **kwargs):
    module.zero_grad(set_to_none=True)
    leaf = hidden.detach().clone().requires_grad_(True)
    out = forward(module, leaf, **kwargs)
    out.backward(grad)
    return out.detach(), leaf.grad, module.conv1d.weight.grad


def _dynamic_fwd_bwd(forward, module, hidden, dynamic_input, grad, **kwargs):
    module.zero_grad(set_to_none=True)
    leaves = [t.detach().clone().requires_grad_(True) for t in (hidden, dynamic_input)]
    out = forward(module, *leaves, **kwargs)
    out.backward(grad)
    return out.detach(), *(leaf.grad for leaf in leaves), module.static_weight.grad, module.weight_proj.weight.grad


def _static_oracle(module, hidden, conv_mask=None, positions=None):
    return short_convolution_eager(hidden, module.conv1d.weight, conv_mask, positions)


def _dynamic_oracle(module, hidden, dynamic_input, conv_mask=None, positions=None):
    dynamic = module.weight_proj(dynamic_input)
    return dynamic_short_convolution_eager(
        hidden, dynamic, module.static_weight, module.num_heads, conv_mask, positions
    )


def _assert_all_close(actual, reference, tol):
    for index, (a, r) in enumerate(zip(actual, reference, strict=True)):
        assert a.shape == r.shape and a.dtype == r.dtype, f"output {index}"
        if r.numel():
            assert r.abs().max() > 0, f"premise: output {index} is not zero"
            assert max_abs_rel_err(a, r) < tol, f"output {index}"


@pytest.mark.parametrize("masked", [False, True], ids=["unmasked", "masked"])
@pytest.mark.parametrize("strided", [False, True], ids=["contiguous", "strided"])
@pytest.mark.parametrize("shape", [(2, 9), (1, 1), (3, 17)], ids=str)
def test_static_oracle_is_the_upstream_module(shape, strided, masked):
    module = _static()
    hidden, _, mask, grad = _states(*shape, strided=strided)
    conv_mask = mask if masked else None
    upstream = _static_fwd_bwd(
        inkling2_family.UPSTREAM_SHORT_CONVOLUTION_FORWARD, module, hidden, grad, conv_mask=conv_mask
    )
    oracle = _static_fwd_bwd(_static_oracle, module, hidden, grad, conv_mask=conv_mask)
    _assert_all_close(oracle, upstream, 1e-6)


@pytest.mark.parametrize("masked", [False, True], ids=["unmasked", "masked"])
@pytest.mark.parametrize("strided", [False, True], ids=["contiguous", "strided"])
@pytest.mark.parametrize("shape", [(2, 9), (1, 1), (3, 17)], ids=str)
def test_dynamic_oracle_is_the_upstream_module(shape, strided, masked):
    module = _dynamic()
    hidden, dynamic_input, mask, grad = _states(*shape, strided=strided)
    conv_mask = mask if masked else None
    upstream = _dynamic_fwd_bwd(
        inkling2_family.UPSTREAM_DYNAMIC_SHORT_CONVOLUTION_FORWARD,
        module,
        hidden,
        dynamic_input,
        grad,
        conv_mask=conv_mask,
    )
    oracle = _dynamic_fwd_bwd(_dynamic_oracle, module, hidden, dynamic_input, grad, conv_mask=conv_mask)
    _assert_all_close(oracle, upstream, 1e-6)


def test_oracles_take_a_batch_of_no_rows():
    """Upstream's static convolution takes no rows; its dynamic one's head reshape refuses them, and its conv a row of
    no tokens, which no step builds."""
    hidden, dynamic_input, _, _ = _states(0, 9)
    static = _static()
    upstream = inkling2_family.UPSTREAM_SHORT_CONVOLUTION_FORWARD(static, hidden)
    assert upstream.shape == (0, 9, WIDTH)
    assert torch.equal(_static_oracle(static, hidden), upstream)
    assert _dynamic_oracle(_dynamic(), hidden, dynamic_input).shape == (0, 9, WIDTH)


def _per_document(fwd_bwd, inputs, grad):
    """Each document of the packed row through ``fwd_bwd`` alone: outputs and input gradients concatenated, weight
    gradients summed."""
    parts, start = [], 0
    for n in DOCUMENTS:
        piece = slice(start, start + n)
        parts.append(fwd_bwd(*(t[:, piece] for t in inputs), grad[:, piece]))
        start += n
    # The output and each input's gradient are per token; the rest are weight gradients.
    return [
        torch.cat(column, dim=1) if index <= len(inputs) else sum(column)
        for index, column in enumerate(zip(*parts, strict=True))
    ]


def test_packed_static_oracle_is_upstream_on_each_document_and_the_cpu_seam():
    inkling2_family.apply_inkling2_patches()
    module = _static()
    hidden, _, _, grad = _states(1, sum(DOCUMENTS))
    positions = _positions()
    oracle = _static_fwd_bwd(_static_oracle, module, hidden, grad, positions=positions)
    alone = _per_document(
        lambda h, g: _static_fwd_bwd(inkling2_family.UPSTREAM_SHORT_CONVOLUTION_FORWARD, module, h, g), (hidden,), grad
    )
    _assert_all_close(oracle, alone, 1e-6)
    module.document_positions = positions
    seam = _static_fwd_bwd(Inkling2ShortConvolution.forward, module, hidden, grad)
    _assert_all_close(oracle, seam, 1e-6)
    whole = _static_fwd_bwd(inkling2_family.UPSTREAM_SHORT_CONVOLUTION_FORWARD, module, hidden, grad)
    assert max_abs_rel_err(whole[0], oracle[0]) > 1e-2, "premise: the taps cross a document start"


def test_packed_dynamic_oracle_is_upstream_on_each_document_and_the_cpu_seam():
    inkling2_family.apply_inkling2_patches()
    module = _dynamic()
    hidden, dynamic_input, _, grad = _states(1, sum(DOCUMENTS))
    positions = _positions()
    oracle = _dynamic_fwd_bwd(_dynamic_oracle, module, hidden, dynamic_input, grad, positions=positions)
    upstream = inkling2_family.UPSTREAM_DYNAMIC_SHORT_CONVOLUTION_FORWARD
    alone = _per_document(lambda h, d, g: _dynamic_fwd_bwd(upstream, module, h, d, g), (hidden, dynamic_input), grad)
    _assert_all_close(oracle, alone, 1e-6)
    module.document_positions = positions
    seam = _dynamic_fwd_bwd(Inkling2DynamicShortConvolution.forward, module, hidden, dynamic_input, grad)
    _assert_all_close(oracle, seam, 1e-6)


@pytest.mark.parametrize("packed", [False, True], ids=["one_document", "packed"])
def test_the_seam_hands_causal_conv1d_aligned_states(packed):
    """causal_conv1d's CUDA kernel reads 16-byte vectors from the first state, and fp32 states reach it uncopied: a
    view one element in reaches it aligned, through upstream's forward and the packed row's correction alike. The
    states pass for CUDA ones with the kernel pairs off, so the seam's eager path runs here as on a GPU."""
    inkling2_family.apply_inkling2_patches()
    module = _static()
    module.document_positions = _positions() if packed else None
    seq_len = sum(DOCUMENTS)
    generator = torch.Generator().manual_seed(0)
    hidden = torch.randn(1, seq_len, 2 * WIDTH, generator=generator)[..., 1 : WIDTH + 1]
    grad = torch.randn(1, seq_len, WIDTH, generator=generator)
    assert hidden.data_ptr() % 16, "premise: the states sit off a 16-byte boundary"
    offsets = []
    upstream_conv = inkling2_modeling.causal_conv1d_fn

    def recording(states, *args, **kwargs):
        offsets.append(states.data_ptr() % 16)
        return upstream_conv(states, *args, **kwargs)

    module.zero_grad(set_to_none=True)
    leaf = hidden.detach().requires_grad_(True)
    with (
        patch.object(inkling2_modeling, "causal_conv1d_fn", recording),
        patch.object(inkling2_family, "fused_short_convolution_enabled", lambda: False),
        patch.object(torch.Tensor, "is_cuda", property(lambda tensor: True)),
    ):
        out = Inkling2ShortConvolution.forward(module, leaf)
    out.backward(grad)
    assert offsets == [0]
    seam = out.detach(), leaf.grad, module.conv1d.weight.grad
    oracle = _static_fwd_bwd(_static_oracle, module, hidden, grad, positions=module.document_positions)
    _assert_all_close(seam, oracle, 1e-6)


def test_bf16_taps_run_the_oracle_on_fp32_states():
    """On CUDA, causal_conv1d sums upstream's fp32 states against the taps upcast; the oracle does the same and keeps
    the states unrounded, which the CPU torch fallback would round to the taps' dtype first."""
    module = _static(torch.bfloat16)
    hidden, _, _, _ = _states(2, 9)
    out = _static_oracle(module, hidden)
    reference = short_convolution_eager(hidden, module.conv1d.weight.float())
    assert out.dtype == torch.float32
    assert torch.equal(out, reference)


@pytest.mark.parametrize("masked", [False, True], ids=["unmasked", "masked"])
@pytest.mark.parametrize("packed", [False, True], ids=["one_document", "packed"])
def test_static_closed_form_gradient_is_autograds(packed, masked):
    batch = 1 if packed else 2
    hidden, _, mask, grad = _states(batch, sum(DOCUMENTS), torch.float64)
    weight = torch.randn(WIDTH, 1, KERNEL_SIZE, dtype=torch.float64, generator=torch.Generator().manual_seed(5))
    conv_mask = mask if masked else None
    positions = _positions() if packed else None
    leaves = [t.clone().requires_grad_(True) for t in (hidden, weight)]
    short_convolution_eager(*leaves, conv_mask, positions).backward(grad)
    closed = short_convolution_closed_form(hidden, weight, conv_mask, positions, grad)
    for actual, leaf in zip(closed, leaves, strict=True):
        assert ((actual - leaf.grad).abs().max() / leaf.grad.abs().max()).item() < FP64_REL_TOL
    # The check sees the convolution's term: the residual's alone misses by far more than the tolerance.
    residual_only = grad / (KERNEL_SIZE + 1) ** 0.5
    assert ((residual_only - leaves[0].grad).abs().max() / leaves[0].grad.abs().max()).item() > 1e-2


@pytest.mark.parametrize("masked", [False, True], ids=["unmasked", "masked"])
@pytest.mark.parametrize("packed", [False, True], ids=["one_document", "packed"])
def test_dynamic_closed_form_gradient_is_autograds(packed, masked):
    batch = 1 if packed else 2
    seq_len = sum(DOCUMENTS)
    hidden, _, mask, grad = _states(batch, seq_len, torch.float64)
    generator = torch.Generator().manual_seed(5)
    dynamic = torch.randn(batch, seq_len, HEADS * KERNEL_SIZE, dtype=torch.float64, generator=generator)
    static = torch.randn(KERNEL_SIZE, WIDTH, dtype=torch.float64, generator=generator)
    conv_mask = mask if masked else None
    positions = _positions() if packed else None
    leaves = [t.clone().requires_grad_(True) for t in (hidden, dynamic, static)]
    dynamic_short_convolution_eager(leaves[0], leaves[1], leaves[2], HEADS, conv_mask, positions).backward(grad)
    closed = dynamic_short_convolution_closed_form(hidden, dynamic, static, HEADS, conv_mask, positions, grad)
    for actual, leaf in zip(closed, leaves, strict=True):
        assert ((actual - leaf.grad).abs().max() / leaf.grad.abs().max()).item() < FP64_REL_TOL
    # The per-token taps enter the input's gradient: the static taps' term alone misses.
    without_dynamic = dynamic_short_convolution_closed_form(
        hidden, torch.zeros_like(dynamic), static, HEADS, conv_mask, positions, grad
    )[0]
    assert ((without_dynamic - leaves[0].grad).abs().max() / leaves[0].grad.abs().max()).item() > 1e-2


def test_patch_keeps_cpu_on_the_eager_convolutions():
    inkling2_family.apply_inkling2_patches()
    static, dynamic = _static(), _dynamic()
    hidden, dynamic_input, _, _ = _states(2, 9)
    upstream_static = inkling2_family.UPSTREAM_SHORT_CONVOLUTION_FORWARD
    upstream_dynamic = inkling2_family.UPSTREAM_DYNAMIC_SHORT_CONVOLUTION_FORWARD
    assert torch.equal(static(hidden), upstream_static(static, hidden))
    assert torch.equal(dynamic(hidden, dynamic_input), upstream_dynamic(dynamic, hidden, dynamic_input))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
