#!/usr/bin/env python
"""Inkling's fused softcapped SwiGLU matches the eager oracle forward and backward, on contiguous halves and on the
strided halves the expert layer chunks off a packed ``[gate | up]`` projection, and the patched modules take it on CUDA.
Each case drives the backward with a fixed random upstream gradient, so every term of the gradient carries its scale."""

from unittest.mock import patch

import torch
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2.modeling_inkling2 import Inkling2SoftcappedSwiGLU
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopSoftcappedSwiGLU

from halo.kernels.softcapped_glu import _FusedSoftcappedGLU, fused_softcapped_silu_mul, softcapped_silu_mul_eager
from halo.models.families import inkling2 as inkling2_family
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import max_abs_rel_err

# Inkling 2's release caps, then a pair well inside the inputs' scale: run second, it fails if the first launch's caps
# were baked into the binary.
SOFTCAPS = ((4.0, 25.0), (0.5, 0.3))
# fp32: the kernel's libdevice tanh and fast sigmoid against torch's, a few ulp amplified by the 1 - tanh^2 cancellation
# on saturated elements. bf16: one output rounding apart where the fp32 values straddle a bf16 boundary.
DTYPE_TOLS = ((torch.float32, 1e-5), (torch.bfloat16, 2e-2))
WIDTHS = (2304, 1024, 5)  # Inkling-2-Mini's expert width, the narrow-tile launch, and one masking a partial tile.
ROW_COUNTS = (0, 1, 333, 4099)


def _packed(n, width, dtype, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    gate_up = torch.randn(n, 2 * width, generator=generator, device="cuda", dtype=dtype) * 8
    grad = torch.randn(n, width, generator=generator, device="cuda", dtype=dtype)
    return gate_up, grad


def _run(combine, gate_up, grad, strided):
    leaf = gate_up.clone().requires_grad_(True)
    gate, up = leaf.chunk(2, dim=-1)
    if not strided:
        gate, up = gate.contiguous(), up.contiguous()
    out = combine(gate, up)
    out.backward(grad)
    return out.detach(), leaf.grad


def test_kernel_matches_eager(caps, dtype, tol, width, n, strided):
    gate_up, grad = _packed(n, width, dtype, seed=width + n)
    fused_out, fused_grad = _run(lambda g, u: fused_softcapped_silu_mul(g, u, *caps), gate_up, grad, strided)
    eager_out, eager_grad = _run(lambda g, u: softcapped_silu_mul_eager(g, u, *caps), gate_up, grad, strided)
    assert fused_out.dtype == dtype and fused_grad.dtype == dtype
    if n == 0:
        assert fused_out.shape == eager_out.shape and fused_grad.shape == eager_grad.shape
        return
    assert max_abs_rel_err(fused_out, eager_out) < tol
    assert max_abs_rel_err(fused_grad, eager_grad) < tol


def test_swapped_caps_fail():
    """The tolerance is tight enough to see the caps exchanged."""
    caps = SOFTCAPS[1]
    gate_up, grad = _packed(333, 2304, torch.float32, seed=7)
    swapped_out, _ = _run(lambda g, u: fused_softcapped_silu_mul(g, u, *reversed(caps)), gate_up, grad, True)
    eager_out, _ = _run(lambda g, u: softcapped_silu_mul_eager(g, u, *caps), gate_up, grad, True)
    assert max_abs_rel_err(swapped_out, eager_out) > 1e-2


def test_runs_are_bit_identical():
    gate_up, grad = _packed(4099, 2304, torch.bfloat16, seed=3)
    first = _run(lambda g, u: fused_softcapped_silu_mul(g, u, *SOFTCAPS[0]), gate_up, grad, True)
    second = _run(lambda g, u: fused_softcapped_silu_mul(g, u, *SOFTCAPS[0]), gate_up, grad, True)
    assert torch.equal(first[0], second[0]) and torch.equal(first[1], second[1])


def test_patched_modules_take_the_kernel_and_match_eager():
    inkling2_family.apply_inkling2_patches()
    calls = 0
    original_apply = _FusedSoftcappedGLU.apply

    def counting_apply(*args):
        nonlocal calls
        calls += 1
        return original_apply(*args)

    gate_up, grad = _packed(333, 2304, torch.bfloat16, seed=11)
    for module_cls, config_cls in (
        (Inkling2SoftcappedSwiGLU, Inkling2TextConfig),
        (Inkling2LoopSoftcappedSwiGLU, Inkling2LoopTextConfig),
    ):
        module = module_cls(config_cls(mlp_gate_softcap=4.0, mlp_up_softcap=25.0)).cuda()
        calls = 0
        with patch.object(_FusedSoftcappedGLU, "apply", counting_apply):
            fused_out, fused_grad = _run(module, gate_up, grad, True)
        assert calls == 1, module_cls.__name__
        with patch.object(inkling2_family, "fused_softcapped_glu_enabled", lambda: False):
            eager_out, eager_grad = _run(module, gate_up, grad, True)
        assert max_abs_rel_err(fused_out, eager_out) < 2e-2
        assert max_abs_rel_err(fused_grad, eager_grad) < 2e-2


@gpu_test_main(exact_world_size=1, prefix="softcapped_glu", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for caps in SOFTCAPS:
        for dtype, tol in DTYPE_TOLS:
            for width in WIDTHS:
                for n in ROW_COUNTS:
                    for strided in (True, False):
                        record_check(
                            checks,
                            f"kernel_matches_eager[{caps}-{dtype}-W{width}-N{n}-{'strided' if strided else 'contig'}]",
                            lambda: test_kernel_matches_eager(caps, dtype, tol, width, n, strided),
                        )
    record_check(checks, "swapped_caps_fail", test_swapped_caps_fail)
    record_check(checks, "runs_are_bit_identical", test_runs_are_bit_identical)
    record_check(
        checks, "patched_modules_take_the_kernel_and_match_eager", test_patched_modules_take_the_kernel_and_match_eager
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
