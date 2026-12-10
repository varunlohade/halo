#!/usr/bin/env python
"""Inkling 2's attention L2 clips: the eager oracle is the upstream modules, the closed-form gradient the kernel pair
computes term for term is autograd's in fp64 (zero vectors and a clip factor of exactly 1 included), and the family's
patched ``L2Clip``, ``ScaledL2Clip`` and ``LogScaledL2Clip`` forwards hand the kernel the states, scale and threshold
upstream uses. The Triton bodies are `tests/gpu/kernels/test_l2_clip.py`'s."""

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

from halo.kernels.l2_clip import l2_clip_closed_form, l2_clip_eager
from halo.models.families import inkling2 as inkling2_family
from tests.common.numerics import max_abs_rel_err

HEADS, WIDTH = 3, 20
THRESHOLD = 4.0
# fp64 on both sides: ~100x their measured worst disagreement (1e-15), and far below a gradient missing a term (~0.1).
FP64_REL_TOL = 1e-13


def _states(dtype: torch.dtype, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``[2, 7, H, D]`` head vectors whose norms straddle the threshold, two of them zero; a scale spread around 1;
    an upstream gradient."""
    generator = torch.Generator().manual_seed(seed)
    states = torch.randn(2, 7, HEADS, WIDTH, generator=generator, dtype=torch.float64)
    states = states * torch.linspace(0.1, 3.0, 7, dtype=torch.float64)[:, None, None]
    states[0, 3, 1] = 0
    states[1, 6, 2] = 0
    scale = 1 + 0.5 * torch.randn(HEADS, WIDTH, generator=generator, dtype=torch.float64)
    grad = torch.randn(states.shape, generator=generator, dtype=torch.float64)
    return states.to(dtype), scale.to(dtype), grad.to(dtype)


def _clip_at_exactly_one(dtype: torch.dtype) -> tuple[torch.Tensor, float]:
    """A ``[3, 4, 0, ...]`` vector, norm exactly 5 in any summation order, and the threshold nearest 5 whose clip
    factor ``threshold * (1 / (5 + 1e-6))`` rounds to exactly 1 at ``dtype``."""
    vector = torch.zeros(WIDTH, dtype=dtype)
    vector[:2] = torch.tensor([3.0, 4.0], dtype=dtype)
    reciprocal = (torch.tensor(5.0, dtype=dtype) + 1e-6).reciprocal()
    threshold = (1 / reciprocal).to(dtype)
    for _ in range(64):
        if (reciprocal * threshold).item() == 1.0:
            return vector, threshold.item()
        step = torch.tensor(-1.0 if (reciprocal * threshold).item() > 1.0 else 6.0, dtype=dtype)
        threshold = torch.nextafter(threshold, step)
    raise AssertionError("no threshold puts the clip factor at exactly 1")


def _autograd(states, scale, grad, threshold):
    """Upstream's maths at the states' dtype (fp64 here, which upstream's ``.float()`` would round)."""
    leaves = [states.clone().requires_grad_(True), None if scale is None else scale.clone().requires_grad_(True)]
    y = leaves[0] if scale is None else leaves[0] * leaves[1]
    norm = torch.linalg.vector_norm(y, dim=-1, keepdim=True)
    (y * (threshold / (norm + 1e-6)).clamp(max=1.0)).backward(grad)
    return leaves[0].grad, None if scale is None else leaves[1].grad


@pytest.mark.parametrize("scaled", [True, False], ids=["scaled", "plain"])
def test_closed_form_gradient_is_autograds(scaled):
    states, scale, grad = _states(torch.float64)
    scale = scale if scaled else None
    closed = l2_clip_closed_form(states, scale, THRESHOLD, grad)
    reference = _autograd(states, scale, grad, THRESHOLD)
    for actual, expected in zip(closed, reference, strict=True):
        if expected is None:
            assert actual is None
            continue
        assert ((actual - expected).abs().max() / expected.abs().max()).item() < FP64_REL_TOL
    # Zero vectors take the incoming gradient as is (clip factor 1, no norm term).
    assert torch.equal(closed[0][0, 3, 1], (grad * (scale if scaled else 1))[0, 3, 1])
    # The check sees the norm's term: the clip factor alone misses by far more than the tolerance.
    y = states * scale if scaled else states
    factor = (THRESHOLD / (torch.linalg.vector_norm(y, dim=-1, keepdim=True) + 1e-6)).clamp(max=1.0)
    factor_only = grad * factor * (scale if scaled else 1)
    assert ((factor_only - reference[0]).abs().max() / reference[0].abs().max()).item() > 1e-2


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_clamp_passes_its_gradient_at_a_factor_of_exactly_one(dtype):
    vector, threshold = _clip_at_exactly_one(dtype)
    grad = torch.linspace(-1, 1, WIDTH, dtype=dtype)
    closed, _ = l2_clip_closed_form(vector, None, threshold, grad)
    reference, _ = _autograd(vector, None, grad, threshold)
    assert max_abs_rel_err(closed, reference) < 1e-6
    # At equality the norm's term is in: the incoming gradient alone differs.
    assert max_abs_rel_err(grad, reference) > 1e-2


def test_oracle_is_the_upstream_modules():
    states, scale, _ = _states(torch.bfloat16)
    plain = inkling2_loop_modeling.Inkling2LoopL2Clip(THRESHOLD)
    scaled = inkling2_loop_modeling.Inkling2LoopScaledL2Clip(HEADS, WIDTH, THRESHOLD)
    with torch.no_grad():
        scaled.scale.copy_(scale.float())
    assert torch.equal(l2_clip_eager(states, None, THRESHOLD), plain(states))
    assert torch.equal(l2_clip_eager(states, scaled.scale, THRESHOLD), scaled(states))
    assert l2_clip_eager(states, None, THRESHOLD).dtype == torch.bfloat16


class _ClosedFormClip(torch.autograd.Function):
    """The kernel pair's contract in torch: the eager forward, the closed-form backward."""

    @staticmethod
    def forward(ctx, states, scale, threshold):
        ctx.save_for_backward(states, scale)
        ctx.threshold = threshold
        return l2_clip_eager(states, scale, threshold)

    @staticmethod
    def backward(ctx, grad):
        states, scale = ctx.saved_tensors
        d_states, d_scale = l2_clip_closed_form(
            states.float(), None if scale is None else scale.float(), ctx.threshold, grad.float()
        )
        return d_states.to(states.dtype), None if d_scale is None else d_scale.to(scale.dtype), None


@pytest.fixture
def closed_form_seam(monkeypatch):
    """While ``seam["fused"]`` holds, the patched forwards take the fused path on CPU, with the closed form in place of
    the kernel pair; ``seam["calls"]`` records the threshold of each fused call."""
    inkling2_family.apply_inkling2_patches()
    seam = {"fused": True, "calls": []}

    def fused(states, scale, threshold):
        seam["calls"].append(threshold)
        return _ClosedFormClip.apply(states, scale, threshold)

    monkeypatch.setattr(inkling2_family, "_takes_fused_l2_clip", lambda states: seam["fused"])
    monkeypatch.setattr(inkling2_family, "fused_l2_clip", fused)
    return seam


def _config() -> Inkling2LoopTextConfig:
    return Inkling2LoopTextConfig(log_scaling_alpha=0.1, log_scaling_n_floor=4)


def _modules(modeling, prefix):
    torch.manual_seed(0)
    scaled = getattr(modeling, f"{prefix}ScaledL2Clip")(HEADS, WIDTH, THRESHOLD)
    log_scaled = getattr(modeling, f"{prefix}LogScaledL2Clip")(_config(), HEADS, WIDTH, THRESHOLD)
    for module in (scaled, log_scaled):
        with torch.no_grad():
            module.scale.normal_(1.0, 0.5)
    return getattr(modeling, f"{prefix}L2Clip")(THRESHOLD), scaled, log_scaled


def _fwd_bwd(module, forward, states, grad, position_ids):
    """``forward``'s output and the gradients of the states and the module's scale."""
    module.zero_grad(set_to_none=True)
    leaf = states.clone().requires_grad_(True)
    args = () if isinstance(module, _PLAIN) else (position_ids,)
    out = forward(module, leaf, *args)
    out.backward(grad.to(out.dtype))
    scale = getattr(module, "scale", None)
    return out.detach(), leaf.grad, None if scale is None else scale.grad


_PLAIN = (inkling2_modeling.Inkling2L2Clip, inkling2_loop_modeling.Inkling2LoopL2Clip)
_UPSTREAM = {
    "L2Clip": inkling2_family.UPSTREAM_L2_CLIP_FORWARDS,
    "ScaledL2Clip": inkling2_family.UPSTREAM_SCALED_L2_CLIP_FORWARDS,
    "LogScaledL2Clip": inkling2_family.UPSTREAM_LOG_SCALED_L2_CLIP_FORWARDS,
}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("strided", [False, True], ids=["contiguous", "strided"])
@pytest.mark.parametrize(
    "modeling, prefix",
    [(inkling2_modeling, "Inkling2"), (inkling2_loop_modeling, "Inkling2Loop")],
    ids=["inkling2", "inkling2_loop"],
)
def test_patched_clips_match_upstream(closed_form_seam, modeling, prefix, strided, dtype):
    """Outputs and the gradients of the states and of the trainable scale, on contiguous heads and on heads viewed off
    a ``[..., D, T]`` channel-first buffer as a short convolution leaves the keys."""
    states, _, grad = _states(dtype)
    if strided:
        states = states.permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2)
        assert states.stride(-1) != 1
    position_ids = torch.arange(7).expand(2, 7)
    for name, module in zip(("L2Clip", "ScaledL2Clip", "LogScaledL2Clip"), _modules(modeling, prefix), strict=True):
        closed_form_seam.update(fused=True, calls=[])
        patched = _fwd_bwd(module, type(module).forward, states, grad, position_ids)
        assert closed_form_seam["calls"] == [THRESHOLD], f"{name}: the patched forward did not take one fused call"
        closed_form_seam["fused"] = False
        upstream = _fwd_bwd(module, _UPSTREAM[name][prefix], states, grad, position_ids)
        tol = 1e-5 if dtype == torch.float32 else 1e-2
        for index, (actual, reference) in enumerate(zip(patched, upstream, strict=True)):
            if reference is None:
                assert actual is None, f"{name}: output {index}"
                continue
            assert actual.dtype == reference.dtype and actual.shape == reference.shape, f"{name}: output {index}"
            assert reference.abs().max() > 0, f"premise: {name} output {index} is not zero"
            assert max_abs_rel_err(actual, reference) < tol, f"{name}: output {index}"


def test_patch_keeps_cpu_and_autocast_on_upstream():
    inkling2_family.apply_inkling2_patches()
    states, _, _ = _states(torch.float32)
    assert not inkling2_family._takes_fused_l2_clip(states)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert not inkling2_family._takes_fused_l2_clip(states)
    plain, scaled, log_scaled = _modules(inkling2_loop_modeling, "Inkling2Loop")
    position_ids = torch.arange(7).expand(2, 7)
    assert torch.equal(plain(states), _UPSTREAM["L2Clip"]["Inkling2Loop"](plain, states))
    assert torch.equal(scaled(states), _UPSTREAM["ScaledL2Clip"]["Inkling2Loop"](scaled, states))
    assert torch.equal(
        log_scaled(states, position_ids),
        _UPSTREAM["LogScaledL2Clip"]["Inkling2Loop"](log_scaled, states, position_ids),
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
