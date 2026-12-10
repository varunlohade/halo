#!/usr/bin/env python
"""Inkling 2's fused attention L2 clip kernels match upstream's eager maths, forward and backward (the trainable
scale's gradient included), on contiguous heads, on heads sliced from a wider projection and on channel-first heads
as a short convolution leaves the keys, with zero vectors, a clip factor of exactly 1, repeat runs and a reentrant
checkpoint's replay; and the patched modules take them on CUDA. Each case drives the backward with a fixed random
upstream gradient, so every term of the gradient carries its real scale."""

from unittest.mock import patch

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch.utils.checkpoint import checkpoint
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

from halo.kernels.l2_clip import _FusedL2Clip, fused_l2_clip, l2_clip_eager
from halo.models.families import inkling2 as inkling2_family
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import max_abs_rel_err

HEADS = 4
THRESHOLD = 4.0
# Inkling 2's head dim, its relative-state width ``d_rel``, and an odd width that masks a partial tile.
WIDTHS = (128, 16, 5)
TOKEN_COUNTS = (0, 1, 333, 4099)
LAYOUTS = ("contiguous", "sliced", "channel_first")
# (dtype, tolerance). fp32: the kernels sum a vector and the scale gradient in another order than torch, a few ulp.
# bf16: one rounding apart where an fp32 value straddles a bf16 boundary.
DTYPE_TOLS = ((torch.float32, 2e-5), (torch.bfloat16, 1e-2))


def _states(n, width, dtype, layout, seed):
    """``[n, HEADS, width]`` head vectors whose norms straddle the threshold, every seventh one zero, in ``layout``:
    contiguous, sliced from a ``[n, 3 * HEADS * width]`` projection, or transposed out of a ``[HEADS * width, n]``
    buffer; a scale spread around 1 and an upstream gradient, both at ``dtype``."""
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def draw(*shape):
        return torch.randn(*shape, generator=generator, device="cuda")

    states = draw(n, HEADS, width) * torch.linspace(0.1, 3.0, HEADS, device="cuda")[:, None] * (8 / width) ** 0.5
    states.view(-1, width)[::7] = 0
    states = states.to(dtype)
    if layout == "sliced":
        wide = draw(n, 3 * HEADS * width).to(dtype)
        wide[:, HEADS * width : 2 * HEADS * width] = states.reshape(n, -1)
        states = wide[:, HEADS * width : 2 * HEADS * width].view(n, HEADS, width)
    elif layout == "channel_first":
        states = states.reshape(n, -1).T.contiguous().T.view(n, HEADS, width)
    scale = 1 + 0.5 * draw(HEADS, width)
    return states, scale.to(dtype), draw(n, HEADS, width).to(dtype)


def _fwd_bwd(fn, states, scale, grad, threshold=THRESHOLD):
    """The output and the gradients of the states and of the scale."""
    leaf = states.detach().clone().requires_grad_(True)
    if leaf.stride() != states.stride():
        leaf = torch.empty_strided(states.shape, states.stride(), device="cuda", dtype=states.dtype)
        leaf = leaf.copy_(states).requires_grad_(True)
    scale_leaf = None if scale is None else scale.detach().clone().requires_grad_(True)
    out = fn(leaf, scale_leaf, threshold)
    out.backward(grad)
    return out.detach(), leaf.grad, None if scale is None else scale_leaf.grad


def _assert_close(fused, eager, tol, label):
    for index, (actual, reference) in enumerate(zip(fused, eager, strict=True)):
        if reference is None:
            assert actual is None, f"{label}: output {index}"
            continue
        assert actual.dtype == reference.dtype and actual.shape == reference.shape, f"{label}: output {index}"
        if reference.numel():
            rel = max_abs_rel_err(actual, reference)
            assert rel < tol, f"{label}: output {index} rel err {rel:.2e}"


def test_kernels_match_eager(dtype, tol, width, n, layout, scaled):
    states, scale, grad = _states(n, width, dtype, layout, seed=width + n)
    scale = scale if scaled else None
    _assert_close(
        _fwd_bwd(fused_l2_clip, states, scale, grad),
        _fwd_bwd(l2_clip_eager, states, scale, grad),
        tol,
        f"{dtype} W{width} N{n} {layout} scaled={scaled}",
    )


def test_zero_vectors_take_the_incoming_gradient():
    states, scale, grad = _states(333, 128, torch.float32, "contiguous", seed=1)
    out, d_states, _ = _fwd_bwd(fused_l2_clip, states, scale, grad)
    zero = states.reshape(-1, 128).abs().sum(-1) == 0
    assert zero.any(), "premise: some vectors are zero"
    assert torch.equal(out.reshape(-1, 128)[zero], torch.zeros_like(out.reshape(-1, 128)[zero]))
    assert torch.equal(d_states.reshape(-1, 128)[zero], (grad * scale).reshape(-1, 128)[zero])


def test_clamp_passes_its_gradient_at_a_factor_of_exactly_one():
    """``[3, 4, 0, ...]`` has norm exactly 5 in any summation order; at the fp32 threshold whose clip factor rounds to
    exactly 1, upstream's clamp passes the norm's gradient, and so must the kernel."""
    vector = torch.zeros(1, 1, 128, device="cuda")
    vector[..., :2] = torch.tensor([3.0, 4.0], device="cuda")
    reciprocal = (torch.tensor(5.0, device="cuda") + 1e-6).reciprocal()
    threshold = 1 / reciprocal
    for _ in range(64):
        if (reciprocal * threshold).item() == 1.0:
            break
        threshold = torch.nextafter(threshold, threshold.new_tensor(-1.0 if (reciprocal * threshold) > 1 else 6.0))
    assert (reciprocal * threshold).item() == 1.0, "premise: a threshold puts the clip factor at exactly 1"
    grad = torch.linspace(-1, 1, 128, device="cuda").view(1, 1, 128)
    scale = torch.ones(1, 128, device="cuda")
    fused = _fwd_bwd(fused_l2_clip, vector, scale, grad, threshold.item())
    eager = _fwd_bwd(l2_clip_eager, vector, scale, grad, threshold.item())
    _assert_close(fused, eager, 1e-6, "factor 1")
    assert max_abs_rel_err(grad, eager[1]) > 1e-2, "premise: at equality the norm's term is in the gradient"


def test_a_dropped_gradient_term_fails():
    """The check above can tell: the gradient through the clip factor alone, the norm's term dropped, misses by far
    more than its tolerance, and so does a scale gradient summed over ``x * scale`` in place of ``x``."""
    states, scale, grad = _states(333, 128, torch.float32, "contiguous", seed=2)
    eager = _fwd_bwd(l2_clip_eager, states, scale, grad)
    y = states * scale
    factor = (THRESHOLD / (torch.linalg.vector_norm(y, dim=-1, keepdim=True) + 1e-6)).clamp(max=1.0)
    assert max_abs_rel_err(grad * factor * scale, eager[1]) > 1e-3
    fused = _fwd_bwd(fused_l2_clip, states, scale, grad)
    d_y = fused[1] / scale
    assert max_abs_rel_err((d_y * y).sum(0), eager[2]) > 1e-3


def test_runs_are_bit_identical():
    states, scale, grad = _states(4099, 128, torch.bfloat16, "sliced", seed=3)
    for a, b in zip(
        _fwd_bwd(fused_l2_clip, states, scale, grad), _fwd_bwd(fused_l2_clip, states, scale, grad), strict=True
    ):
        assert torch.equal(a, b)


def test_reentrant_checkpoint_replays_the_kernels():
    """A reentrant checkpoint runs the forward under no_grad, then again with grad in the backward: same gradients."""
    states, scale, grad = _states(333, 128, torch.bfloat16, "sliced", seed=4)

    def checkpointed(leaf, scale_leaf, threshold):
        return checkpoint(fused_l2_clip, leaf, scale_leaf, threshold, use_reentrant=True)

    for a, b in zip(
        _fwd_bwd(checkpointed, states, scale, grad), _fwd_bwd(fused_l2_clip, states, scale, grad), strict=True
    ):
        assert torch.equal(a, b)


def test_patched_clips_take_the_kernels_and_match_eager():
    """``L2Clip``, ``ScaledL2Clip`` and ``LogScaledL2Clip``, bf16 states and scale, the scale's gradient included."""
    inkling2_family.apply_inkling2_patches()
    states, _, grad = _states(333, 128, torch.bfloat16, "channel_first", seed=5)
    states = states.unsqueeze(0)
    position_ids = torch.arange(333, device="cuda")[None]
    config = Inkling2LoopTextConfig(log_scaling_n_floor=64)
    torch.manual_seed(0)
    modules = (
        inkling2_loop_modeling.Inkling2LoopL2Clip(THRESHOLD),
        inkling2_loop_modeling.Inkling2LoopScaledL2Clip(HEADS, 128, THRESHOLD),
        inkling2_loop_modeling.Inkling2LoopLogScaledL2Clip(config, HEADS, 128, THRESHOLD),
    )
    calls = {"n": 0}
    apply = _FusedL2Clip.apply

    def counting(*args):
        calls["n"] += 1
        return apply(*args)

    def fwd_bwd(module):
        module.zero_grad(set_to_none=True)
        leaf = states.detach().clone().requires_grad_(True)
        out = (
            module(leaf)
            if isinstance(module, inkling2_loop_modeling.Inkling2LoopL2Clip)
            else module(leaf, position_ids)
        )
        out.backward(grad.unsqueeze(0))
        scale = getattr(module, "scale", None)
        return out.detach(), leaf.grad, None if scale is None else scale.grad

    for module in modules:
        module.cuda().to(torch.bfloat16)
        if hasattr(module, "scale"):
            with torch.no_grad():
                module.scale.normal_(1.0, 0.5)
        calls["n"] = 0
        with patch.object(_FusedL2Clip, "apply", counting):
            fused = fwd_bwd(module)
        assert calls["n"] == 1, f"{type(module).__name__} did not take the kernel pair once on CUDA"
        with patch.object(inkling2_family, "fused_l2_clip_enabled", lambda: False):
            eager = fwd_bwd(module)
        _assert_close(fused, eager, 1e-2, type(module).__name__)


@gpu_test_main(exact_world_size=1, prefix="l2_clip", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for dtype, tol in DTYPE_TOLS:
        for width in WIDTHS:
            for n in TOKEN_COUNTS:
                for layout in LAYOUTS:
                    for scaled in (True, False):
                        record_check(
                            checks,
                            f"kernels_match_eager[{dtype}-W{width}-N{n}-{layout}-{'scaled' if scaled else 'plain'}]",
                            lambda: test_kernels_match_eager(dtype, tol, width, n, layout, scaled),
                        )
    record_check(checks, "zero_vectors_take_the_incoming_gradient", test_zero_vectors_take_the_incoming_gradient)
    record_check(
        checks,
        "clamp_passes_its_gradient_at_a_factor_of_exactly_one",
        test_clamp_passes_its_gradient_at_a_factor_of_exactly_one,
    )
    record_check(checks, "a_dropped_gradient_term_fails", test_a_dropped_gradient_term_fails)
    record_check(checks, "runs_are_bit_identical", test_runs_are_bit_identical)
    record_check(checks, "reentrant_checkpoint_replays_the_kernels", test_reentrant_checkpoint_replays_the_kernels)
    record_check(
        checks, "patched_clips_take_the_kernels_and_match_eager", test_patched_clips_take_the_kernels_and_match_eager
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
