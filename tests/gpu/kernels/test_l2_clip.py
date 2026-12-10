#!/usr/bin/env python
"""Inkling 2's fused attention L2 clip kernels match upstream's eager maths, forward and backward (the trainable
scale's gradient included), on contiguous heads, on heads sliced from a wider projection and on channel-first heads
as a short convolution leaves the keys, with zero vectors, a clip factor of exactly 1, mixed dtypes, frozen states or
scale, repeat runs and a reentrant checkpoint's replay; the patched modules take them on CUDA, real projections after
the load-time warm-up compile nothing more, trainable scale or frozen as a LoRA run freezes it, and autocast keeps
upstream's ops. Each case drives the backward with a fixed random upstream gradient, so every term of the gradient
carries its real scale."""

from unittest.mock import patch

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

from halo.kernels import l2_clip
from halo.kernels.l2_clip import _FusedL2Clip, fused_l2_clip, l2_clip_eager
from halo.models.families import inkling2 as inkling2_family
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT
from tests.common.numerics import max_abs_rel_err

HEADS = 4
THRESHOLD = 4.0
# Inkling 2's head dim, its relative-state width ``d_rel``, and an odd width that masks a partial tile.
WIDTHS = (128, 16, 5)
# 33001 gives every width more blocks than the backward has partial rows, so a program loops over several blocks.
TOKEN_COUNTS = (0, 1, 333, 4099, 33001)
LAYOUTS = ("contiguous", "sliced", "channel_first")
# (dtype, tolerance). fp32: the kernels sum a vector and the scale gradient in another order than torch, a few ulp.
# bf16: one rounding apart where an fp32 value straddles a bf16 boundary.
DTYPE_TOLS = ((torch.float32, 2e-5), (torch.bfloat16, 1e-2))
# States and scale at the run dtype, and a scale kept fp32 beside bf16 states or the other way round.
DTYPE_PAIRS = ((torch.bfloat16, torch.float32), (torch.float32, torch.bfloat16))
# (states, scale) gradients: a full fine-tune, a LoRA run's frozen scale, frozen layers below a trained scale.
GRAD_SETS = ((True, True), (True, False), (False, True))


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
        wide[:, HEADS * width : 2 * HEADS * width] = states.flatten(1)
        states = wide[:, HEADS * width : 2 * HEADS * width].view(n, HEADS, width)
    elif layout == "channel_first":
        states = states.flatten(1).T.contiguous().T.view(n, HEADS, width)
    scale = 1 + 0.5 * draw(HEADS, width)
    return states, scale.to(dtype), draw(n, HEADS, width).to(dtype)


def _fwd_bwd(fn, states, scale, grad, threshold=THRESHOLD, states_grad=True, scale_grad=True):
    """The output and the gradients of the states and of the scale, each None where it takes none."""
    leaf = torch.empty_strided(states.shape, states.stride(), device="cuda", dtype=states.dtype).copy_(states)
    leaf.requires_grad_(states_grad)
    scale_leaf = None if scale is None else scale.detach().clone().requires_grad_(scale_grad)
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


def test_mixed_dtypes_and_frozen_operands_match_eager(states_dtype, scale_dtype, states_grad, scale_grad):
    """The scale at another dtype than the states, and a backward that writes only one of the two gradients."""
    states, scale, grad = _states(333, 128, states_dtype, "sliced", seed=6)
    scale = scale.to(scale_dtype)
    grads = {"states_grad": states_grad, "scale_grad": scale_grad}
    fused = _fwd_bwd(fused_l2_clip, states, scale, grad, **grads)
    assert (fused[1] is None) != states_grad and (fused[2] is None) != scale_grad
    label = f"{states_dtype}/{scale_dtype} grads={states_grad},{scale_grad}"
    _assert_close(fused, _fwd_bwd(l2_clip_eager, states, scale, grad, **grads), 1e-2, label)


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
    states, scale, grad = _states(33001, 128, torch.bfloat16, "sliced", seed=3)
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


def _compiled_binaries(kernel) -> int:
    return len(kernel.device_caches[torch.cuda.current_device()][0])


def test_real_projections_compile_nothing_after_the_warmup():
    """Query projections (scaled and log-scaled) and a key projection, the states at the strides their own linear and
    short convolution leave: after ``warm_l2_clips`` each call takes the kernel pair once and compiles no new binary,
    with the scales trainable (a full fine-tune) and frozen as a LoRA run freezes every base parameter after load (the
    states still carry a gradient); outputs and the states' and scales' gradients match upstream's ops."""
    inkling2_family.apply_inkling2_patches()
    config = Inkling2LoopTextConfig(**{**TINY_INKLING2_LOOP_TEXT, "head_dim": 128, "log_scaling_n_floor": 64})
    torch.manual_seed(0)
    projections = nn.ModuleList(
        [
            inkling2_loop_modeling.Inkling2LoopQueryProjection(config, HEADS, 128, log_scaling=False),
            inkling2_loop_modeling.Inkling2LoopQueryProjection(config, HEADS, 128, log_scaling=True),
            inkling2_loop_modeling.Inkling2LoopKeyValueProjection(
                config, HEADS, 128, layer_idx=0, conv_idx=0, is_key=True
            ),
        ]
    ).cuda()
    # The run dtype on the linears and scales; upstream pins the short convolution to fp32.
    for projection in projections:
        projection.linear.to(torch.bfloat16)
        projection.norm.to(torch.bfloat16)
    for projection in projections[:2]:
        with torch.no_grad():
            projection.norm.scale.normal_(1.0, 0.5)
    kernels = (l2_clip._l2_clip_fwd_kernel, l2_clip._l2_clip_bwd_kernel)
    # Start from an empty cache so a variant the warm-up missed shows as a new entry.
    for kernel in kernels:
        kernel.device_caches.clear()
    inkling2_family.warm_l2_clips(projections)
    warm = [_compiled_binaries(kernel) for kernel in kernels]
    hidden = torch.randn(2, 333, config.hidden_size, device="cuda", dtype=torch.bfloat16)
    position_ids = torch.arange(333, device="cuda").expand(2, -1)
    calls = {"n": 0}
    apply = _FusedL2Clip.apply

    def counting(*args):
        calls["n"] += 1
        return apply(*args)

    def fwd_bwd(projection):
        projection.zero_grad(set_to_none=True)
        leaf = hidden.clone().requires_grad_(True)
        query = isinstance(projection, inkling2_loop_modeling.Inkling2LoopQueryProjection)
        out = projection(leaf, position_ids) if query else projection(leaf)
        out.backward(
            torch.randn(out.shape, generator=torch.Generator("cuda").manual_seed(7), device="cuda").to(out.dtype)
        )
        scale = projection.norm.scale.grad if query else None
        return out.detach(), leaf.grad, scale

    for frozen in (False, True):
        for parameter in projections.parameters():
            parameter.requires_grad_(not frozen)
        for projection in projections:
            label = f"{type(projection).__name__} frozen={frozen}"
            calls["n"] = 0
            with patch.object(_FusedL2Clip, "apply", counting):
                fused = fwd_bwd(projection)
            assert calls["n"] == 1, f"{label}: the clip did not take the kernel pair once"
            assert (fused[2] is None) == (frozen or projection is projections[2]), label
            with patch.object(inkling2_family, "fused_l2_clip_enabled", lambda: False):
                eager = fwd_bwd(projection)
            _assert_close(fused, eager, 1e-2, label)
    assert [_compiled_binaries(kernel) for kernel in kernels] == warm, "a step compiled a variant the warm-up missed"


def test_autocast_runs_upstream_ops():
    """Under CUDA autocast the patched clips launch no kernel and return upstream's result bit for bit."""
    inkling2_family.apply_inkling2_patches()
    states = _states(333, 128, torch.bfloat16, "contiguous", seed=8)[0].unsqueeze(0)
    position_ids = torch.arange(333, device="cuda")[None]
    module = inkling2_loop_modeling.Inkling2LoopScaledL2Clip(HEADS, 128, THRESHOLD).cuda()
    upstream = inkling2_family.UPSTREAM_L2_CLIP_FORWARDS["Inkling2Loop", "ScaledL2Clip"]

    def no_kernel(*args):
        raise AssertionError("the clip took the kernel pair under autocast")

    with patch.object(_FusedL2Clip, "apply", no_kernel), torch.autocast("cuda", dtype=torch.bfloat16):
        assert torch.equal(module(states, position_ids), upstream(module, states, position_ids))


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
    for states_dtype, scale_dtype in DTYPE_PAIRS:
        for states_grad, scale_grad in GRAD_SETS:
            record_check(
                checks,
                f"mixed_dtypes_and_frozen_operands_match_eager[{states_dtype}-{scale_dtype}-{states_grad}-{scale_grad}]",
                lambda: test_mixed_dtypes_and_frozen_operands_match_eager(
                    states_dtype, scale_dtype, states_grad, scale_grad
                ),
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
    record_check(
        checks,
        "real_projections_compile_nothing_after_the_warmup",
        test_real_projections_compile_nothing_after_the_warmup,
    )
    record_check(checks, "autocast_runs_upstream_ops", test_autocast_runs_upstream_ops)
    return {"checks": checks}


if __name__ == "__main__":
    run()
