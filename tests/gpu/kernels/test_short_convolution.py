#!/usr/bin/env python
"""Inkling 2's fused short convolution kernels match the eager maths, forward and backward, on contiguous and strided
states, with and without a padding mask and on a packed row, and the patched modules take them on CUDA: outputs and the
gradients of the states, the dynamic input and every tap weight, a frozen tap weight getting none. Each case drives
the backward with a fixed random upstream gradient, so every term of the gradient carries its real scale."""

from contextlib import contextmanager
from unittest.mock import patch

import torch
from transformers.models.inkling2.modeling_inkling2 import (
    Inkling2DynamicShortConvolution,
    Inkling2ShortConvolution,
)

from halo.kernels.short_convolution import (
    _FusedDynamicShortConvolution,
    _FusedShortConvolution,
    dynamic_short_convolution_closed_form,
    dynamic_short_convolution_eager,
    fused_dynamic_short_convolution,
    fused_short_convolution,
    short_convolution_eager,
)
from halo.models.families import inkling2 as inkling2_family
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import max_abs_rel_err

KERNEL_SIZE = 4
# (width, heads): Inkling-2-Mini's K/V width at its 8 heads of 128, a width past the channel tile at three heads of a
# width no power of two, and one under a warp.
WIDTHS = ((1024, 8), (1000, 5), (5, 1))
TOKEN_COUNTS = (0, 1, 333, 4099)
# (state dtype, tap dtype, tolerance). fp32: the kernels sum the taps in another order than torch, a few ulp. bf16
# states: one rounding of the output apart where an fp32 value straddles a bf16 boundary.
DTYPE_TOLS = (
    (torch.float32, torch.float32, 2e-5),
    (torch.bfloat16, torch.bfloat16, 1e-2),
    (torch.float32, torch.bfloat16, 2e-5),
)


def _positions(n):
    """A packed row: a document shorter than the taps, one of a single token, then the rest."""
    lengths = [min(n, 2), min(max(n - 2, 0), 1)]
    lengths.append(n - sum(lengths))
    return torch.cat([torch.arange(length, device="cuda") for length in lengths])[None]


def _states(batch, n, width, heads, dtype, weight_dtype, seed, strided):
    """States at unlike channel scales (a strided slice of a wider tensor when ``strided``), projected taps, a padding
    mask with zeros mid-row, both tap weights and an upstream gradient."""
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def draw(*shape):
        return torch.randn(*shape, generator=generator, device="cuda")

    # Cast before slicing: ``.to`` of a strided slice returns a contiguous copy.
    wide = (draw(batch, n, 2 * width) * 2).to(dtype)
    hidden = wide[..., 1 : width + 1] if strided else wide[..., :width].contiguous()
    dynamic = draw(batch, n, heads * KERNEL_SIZE).to(weight_dtype)
    mask = torch.rand(batch, n, generator=generator, device="cuda") > 0.2
    weight = draw(width, 1, KERNEL_SIZE).to(weight_dtype)
    static = draw(KERNEL_SIZE, width).to(weight_dtype)
    return hidden, dynamic, mask, weight, static, draw(batch, n, width).to(dtype)


def _fwd_bwd(fn, tensors, grad, trained):
    """``fn``'s output and the gradients of each of ``tensors`` ``trained`` marks. The leaves keep the tensors'
    strides: a clone of a strided slice would be contiguous."""
    leaves = [t.detach().requires_grad_(flag) for t, flag in zip(tensors, trained, strict=True)]
    out = fn(*leaves)
    out.backward(grad)
    return (out.detach(), *(leaf.grad for leaf in leaves if leaf.requires_grad))


def _assert_close(fused, eager, tol, label):
    assert len(fused) == len(eager), label
    for index, (actual, reference) in enumerate(zip(fused, eager, strict=True)):
        assert actual.dtype == reference.dtype and actual.shape == reference.shape, f"{label}: output {index}"
        if reference.numel():
            rel = max_abs_rel_err(actual, reference)
            assert rel < tol, f"{label}: output {index} rel err {rel:.2e}"


def test_kernels_match_eager(dtype, weight_dtype, tol, width, heads, n, strided, masked, packed, weight_grad):
    batch = 1 if packed else 2
    hidden, dynamic, mask, weight, static, grad = _states(
        batch, n, width, heads, dtype, weight_dtype, width + n, strided
    )
    if strided and n > 1:
        assert hidden.stride(1) == 2 * width and hidden.storage_offset() == 1
    conv_mask = mask if masked else None
    positions = _positions(n) if packed else None
    label = f"{dtype}/{weight_dtype} W{width} N{n}"
    trained = (True, weight_grad)
    _assert_close(
        _fwd_bwd(lambda h, w: fused_short_convolution(h, w, conv_mask, positions), (hidden, weight), grad, trained),
        _fwd_bwd(lambda h, w: short_convolution_eager(h, w, conv_mask, positions), (hidden, weight), grad, trained),
        tol,
        f"static {label}",
    )
    trained = (True, True, weight_grad)
    tensors = (hidden, dynamic, static)
    _assert_close(
        _fwd_bwd(
            lambda h, d, s: fused_dynamic_short_convolution(h, d, s, heads, conv_mask, positions),
            tensors,
            grad,
            trained,
        ),
        _fwd_bwd(
            lambda h, d, s: dynamic_short_convolution_eager(h, d, s, heads, conv_mask, positions),
            tensors,
            grad,
            trained,
        ),
        tol,
        f"dynamic {label}",
    )


def test_a_wrong_gradient_fails():
    """The check above can tell: the input gradient without the per-token taps' term, and the static taps' gradient
    of a row whose taps cross its document starts, each miss by far more than the tolerance."""
    hidden, dynamic, _, weight, static, grad = _states(1, 333, 1024, 8, torch.float32, torch.float32, 1, True)
    fused = _fwd_bwd(
        lambda h, d, s: fused_dynamic_short_convolution(h, d, s, 8), (hidden, dynamic, static), grad, (True,) * 3
    )
    without_dynamic = dynamic_short_convolution_closed_form(
        hidden.double(), torch.zeros_like(dynamic).double(), static.double(), 8, None, None, grad.double()
    )[0]
    assert max_abs_rel_err(without_dynamic.float(), fused[1]) > 1e-3
    positions = _positions(333)
    packed = _fwd_bwd(lambda h, w: fused_short_convolution(h, w, None, positions), (hidden, weight), grad, (True,) * 2)
    crossing = _fwd_bwd(lambda h, w: short_convolution_eager(h, w), (hidden, weight), grad, (True,) * 2)
    assert max_abs_rel_err(packed[2], crossing[2]) > 1e-3


def test_runs_are_bit_identical():
    hidden, dynamic, mask, weight, static, grad = _states(2, 4099, 1024, 8, torch.bfloat16, torch.bfloat16, 3, True)
    for run in (
        lambda: _fwd_bwd(lambda h, w: fused_short_convolution(h, w, mask), (hidden, weight), grad, (True,) * 2),
        lambda: _fwd_bwd(
            lambda h, d, s: fused_dynamic_short_convolution(h, d, s, 8, mask),
            (hidden, dynamic, static),
            grad,
            (True,) * 3,
        ),
    ):
        for a, b in zip(run(), run(), strict=True):
            assert torch.equal(a, b)


@contextmanager
def _kernel_calls():
    """Counts the kernel pairs' ``apply`` calls made inside the block."""
    calls = {"n": 0}

    def counting(apply):
        def counted(*args):
            calls["n"] += 1
            return apply(*args)

        return counted

    patches = [
        patch.object(cls, "apply", counting(cls.apply))
        for cls in (_FusedShortConvolution, _FusedDynamicShortConvolution)
    ]
    for p in patches:
        p.start()
    try:
        yield calls
    finally:
        for p in patches:
            p.stop()


def _module_fwd_bwd(module, hidden, dynamic_input, grad, conv_mask, positions):
    """The output and the gradients of the states, the dynamic input and every trainable weight of ``module``. The
    states keep their strides."""
    module.zero_grad(set_to_none=True)
    module.document_positions = positions
    leaves = hidden.detach().requires_grad_(True), dynamic_input.detach().requires_grad_(True)
    out = module(leaves[0], leaves[1], conv_mask=conv_mask)
    out.backward(grad)
    grads = [leaf.grad for leaf in leaves if leaf.grad is not None]
    return out.detach(), *grads, *(p.grad for p in module.parameters() if p.requires_grad)


# (state dtype, tap dtype, tolerance): the last is Mini's K/V and sublayer convolutions, fp32 taps on bf16 states.
MODULE_DTYPES = (
    (torch.bfloat16, torch.bfloat16, 1e-2),
    (torch.float32, torch.float32, 2e-5),
    (torch.float32, torch.bfloat16, 2e-5),
    (torch.bfloat16, torch.float32, 1e-2),
)
# (batch, masked, packed): packed documents run as one [1, N] row.
MODULE_LAYOUTS = ((1, False, False), (2, True, False), (1, True, True))


def test_patched_convolutions_take_the_kernels_and_match_upstream():
    """The patched modules against themselves with the switch off (upstream's forward, or on a packed row upstream's
    ops less the crossing taps): strided states, every state and tap dtype mix, a padding mask over two rows, a packed
    row, the taps trained and frozen. Each takes its kernel pair once; under autocast neither does."""
    inkling2_family.apply_inkling2_patches()
    width, heads, n, input_width = 1024, 8, 333, 2304
    for dtype, weight_dtype, tol in MODULE_DTYPES:
        for batch, masked, packed in MODULE_LAYOUTS:
            for frozen in (False, True):
                torch.manual_seed(0)
                static = Inkling2ShortConvolution(width, KERNEL_SIZE, layer_idx=0, conv_idx=0).cuda().to(weight_dtype)
                dynamic = Inkling2DynamicShortConvolution(
                    width, input_width, heads, KERNEL_SIZE, layer_idx=0, conv_idx=0
                )
                dynamic = dynamic.cuda().to(weight_dtype)
                with torch.no_grad():
                    dynamic.static_weight.normal_()
                if frozen:
                    static.conv1d.weight.requires_grad_(False)
                    dynamic.static_weight.requires_grad_(False)
                hidden = torch.randn(batch, n, 2 * width, device="cuda").to(dtype)[..., 1 : width + 1]
                dynamic_input = torch.randn(batch, n, input_width, device="cuda").to(weight_dtype)
                grad = torch.randn(batch, n, width, device="cuda").to(dtype)
                conv_mask = torch.rand(batch, n, device="cuda") > 0.2 if masked else None
                positions = _positions(n) if packed else None
                for module in (static, dynamic):
                    label = (
                        f"{type(module).__name__} {dtype}/{weight_dtype} batch={batch} masked={masked} "
                        f"packed={packed} frozen={frozen}"
                    )
                    with _kernel_calls() as calls:
                        fused = _module_fwd_bwd(module, hidden, dynamic_input, grad, conv_mask, positions)
                    assert calls["n"] == 1, f"{label}: the patched module did not take its kernel pair on CUDA"
                    with patch.object(inkling2_family, "fused_short_convolution_enabled", lambda: False):
                        eager = _module_fwd_bwd(module, hidden, dynamic_input, grad, conv_mask, positions)
                    _assert_close(fused, eager, tol, label)
                    with _kernel_calls() as calls, torch.autocast("cuda", dtype=torch.bfloat16):
                        _module_fwd_bwd(module, hidden, dynamic_input, grad, conv_mask, positions)
                    assert calls["n"] == 0, f"{label}: autocast took the kernel pair"


def test_a_differentiable_mask_is_refused():
    """The backwards give the padding mask no gradient, so a mask that wants one fails loud."""
    hidden, dynamic, mask, weight, static, _ = _states(1, 8, 64, 2, torch.float32, torch.float32, 2, False)
    conv_mask = mask.float().requires_grad_(True)
    for call in (
        lambda: fused_short_convolution(hidden, weight, conv_mask),
        lambda: fused_dynamic_short_convolution(hidden, dynamic, static, 2, conv_mask),
    ):
        try:
            call()
        except ValueError as error:
            assert "conv_mask requires grad" in str(error)
        else:
            raise AssertionError("a differentiable conv_mask passed silently")


def test_seq_idx_is_refused():
    inkling2_family.apply_inkling2_patches()
    module = Inkling2ShortConvolution(64, KERNEL_SIZE, layer_idx=0, conv_idx=0).cuda()
    module.document_positions = None
    hidden = torch.randn(1, 8, 64, device="cuda")
    try:
        module(hidden, seq_idx=torch.zeros(1, 8, dtype=torch.int32, device="cuda"))
    except ValueError as error:
        assert "never sets seq_idx" in str(error)
    else:
        raise AssertionError("seq_idx passed silently")


@gpu_test_main(exact_world_size=1, prefix="short_convolution", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for dtype, weight_dtype, tol in DTYPE_TOLS:
        for width, heads in WIDTHS:
            for n in TOKEN_COUNTS:
                for strided in (True, False):
                    for masked, packed, weight_grad in (
                        (False, False, True),
                        (True, False, False),
                        (False, True, True),
                    ):
                        name = (
                            f"kernels_match_eager[{dtype}-{weight_dtype}-W{width}-N{n}-"
                            f"{'strided' if strided else 'contig'}-mask{masked}-packed{packed}-wgrad{weight_grad}]"
                        )
                        record_check(
                            checks,
                            name,
                            lambda: test_kernels_match_eager(
                                dtype, weight_dtype, tol, width, heads, n, strided, masked, packed, weight_grad
                            ),
                        )
    record_check(checks, "a_wrong_gradient_fails", test_a_wrong_gradient_fails)
    record_check(checks, "runs_are_bit_identical", test_runs_are_bit_identical)
    record_check(
        checks,
        "patched_convolutions_take_the_kernels_and_match_upstream",
        test_patched_convolutions_take_the_kernels_and_match_upstream,
    )
    record_check(checks, "a_differentiable_mask_is_refused", test_a_differentiable_mask_is_refused)
    record_check(checks, "seq_idx_is_refused", test_seq_idx_is_refused)
    return {"checks": checks}


if __name__ == "__main__":
    run()
