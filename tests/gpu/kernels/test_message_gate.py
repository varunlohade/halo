#!/usr/bin/env python
"""Inkling-2-Mini's fused message gate kernels match the eager maths, forward and backward, on contiguous states and on
the strided message the loop unbinds from its ``[..., 4, H]`` stack, and the patched gate takes them on CUDA. Each case
drives the backward with a fixed random upstream gradient, so every term of the gradient carries its real scale."""

from unittest.mock import patch

import torch
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopMessageGate

from halo.kernels.message_gate import (
    _FusedGateInput,
    _FusedGateMix,
    fused_gate_input,
    fused_gate_mix,
    gate_input_eager,
    gate_mix_eager,
)
from halo.models.families import inkling2 as inkling2_family
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import max_abs_rel_err

EPS = 1e-6
# Inkling-2-Mini's width, a width past two column chunks that masks a partial tile, and one under a warp.
WIDTHS = (2304, 2500, 5)
ROW_COUNTS = (0, 1, 333, 4099)
# (projection dtype, tolerance). fp32: the kernels sum a row in another order than torch and take libdevice's tanh,
# a few ulp. bf16: one rounding apart where an fp32 value straddles a bf16 boundary.
DTYPE_TOLS = ((torch.float32, 2e-5), (torch.bfloat16, 1e-2))


def _states(n, width, dtype, seed):
    """``hidden`` and the loop's four stacked messages in fp32 at unlike scales, two gate logits at the projection
    dtype spread from the tanh's linear range into its saturation, and an upstream gradient per kernel."""
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def draw(*shape):
        return torch.randn(n, *shape, generator=generator, device="cuda")

    hidden, messages = draw(width) * 3, draw(4, width) * 0.2
    forget, gain = (draw(width) * 2).to(dtype), (draw(width) * 2).to(dtype)
    return hidden, messages, forget, gain, draw(2 * width).to(dtype), draw(width)


def _message(messages, strided):
    message = messages.unbind(-2)[2]
    return message if strided else message.contiguous()


def _input_fwd_bwd(fn, hidden, messages, dtype, grad, strided):
    hidden, messages = hidden.clone().requires_grad_(True), messages.clone().requires_grad_(True)
    out = fn(hidden, _message(messages, strided), EPS, dtype)
    out.backward(grad)
    return out.detach(), hidden.grad, messages.grad


def _mix_fwd_bwd(fn, forget, gain, hidden, messages, grad, strided):
    leaves = [t.clone().requires_grad_(True) for t in (forget, gain, hidden, messages)]
    out = fn(leaves[0], leaves[1], leaves[2], _message(leaves[3], strided))
    out.backward(grad)
    return (out.detach(), *(leaf.grad for leaf in leaves))


def _assert_close(fused, eager, tol, label):
    for index, (actual, reference) in enumerate(zip(fused, eager, strict=True)):
        assert actual.dtype == reference.dtype and actual.shape == reference.shape, f"{label}: output {index}"
        if reference.numel():
            rel = max_abs_rel_err(actual, reference)
            assert rel < tol, f"{label}: output {index} rel err {rel:.2e}"


def test_kernels_match_eager(dtype, tol, width, n, strided):
    hidden, messages, forget, gain, grad_in, grad_out = _states(n, width, dtype, seed=width + n)
    label = f"{dtype} W{width} N{n}"
    _assert_close(
        _input_fwd_bwd(fused_gate_input, hidden, messages, dtype, grad_in, strided),
        _input_fwd_bwd(gate_input_eager, hidden, messages, dtype, grad_in, strided),
        tol,
        f"input {label}",
    )
    _assert_close(
        _mix_fwd_bwd(fused_gate_mix, forget, gain, hidden, messages, grad_out, strided),
        _mix_fwd_bwd(gate_mix_eager, forget, gain, hidden, messages, grad_out, strided),
        tol,
        f"mix {label}",
    )


def test_a_dropped_gradient_term_fails():
    """The check above can tell: the norm's gradient without its projection term misses by far more than its
    tolerance, and so does a mix with the two gate logits exchanged."""
    hidden, messages, forget, gain, grad_in, grad_out = _states(333, 2304, torch.float32, seed=1)
    eager = _input_fwd_bwd(gate_input_eager, hidden, messages, torch.float32, grad_in, True)
    scale_only = torch.rsqrt(hidden.square().mean(-1, keepdim=True) + EPS) * grad_in[..., :2304]
    assert max_abs_rel_err(scale_only, eager[1]) > 1e-3
    swapped = _mix_fwd_bwd(fused_gate_mix, gain, forget, hidden, messages, grad_out, True)
    assert (
        max_abs_rel_err(swapped[0], _mix_fwd_bwd(gate_mix_eager, forget, gain, hidden, messages, grad_out, True)[0])
        > 1e-2
    )


def test_runs_are_bit_identical():
    hidden, messages, forget, gain, grad_in, grad_out = _states(4099, 2304, torch.bfloat16, seed=3)
    for run in (
        lambda: _input_fwd_bwd(fused_gate_input, hidden, messages, torch.bfloat16, grad_in, True),
        lambda: _mix_fwd_bwd(fused_gate_mix, forget, gain, hidden, messages, grad_out, True),
    ):
        for a, b in zip(run(), run(), strict=True):
            assert torch.equal(a, b)


def test_patched_gate_takes_the_kernels_and_matches_eager():
    """Under the run's bf16 projections, under the fp32 pin on the two gate projections, and all fp32."""
    inkling2_family.apply_inkling2_patches()
    hidden, messages, _, _, _, grad_out = _states(333, 2304, torch.float32, seed=4)
    calls = {"n": 0}
    applies = {cls: cls.apply for cls in (_FusedGateInput, _FusedGateMix)}

    def counting(cls):
        def apply(*args):
            calls["n"] += 1
            return applies[cls](*args)

        return apply

    def fwd_bwd(gate):
        """The output and the gradients of the states and of the three projection weights, so a projection the fused
        path detaches fails too."""
        gate.zero_grad(set_to_none=True)
        leaves = hidden.clone().requires_grad_(True), messages.clone().requires_grad_(True)
        out = gate(leaves[0], _message(leaves[1], True))
        out.backward(grad_out)
        projections = (gate.down_proj, gate.forget_gate_proj, gate.message_gate_proj)
        return out.detach(), leaves[0].grad, leaves[1].grad, *(projection.weight.grad for projection in projections)

    for down_dtype, gate_dtype, tol in (
        (torch.bfloat16, torch.bfloat16, 1e-2),
        (torch.bfloat16, torch.float32, 1e-2),
        (torch.float32, torch.float32, 2e-5),
    ):
        torch.manual_seed(0)
        gate = Inkling2LoopMessageGate(Inkling2LoopTextConfig(hidden_size=2304, rms_norm_eps=EPS)).cuda()
        gate.down_proj.to(down_dtype)
        gate.forget_gate_proj.to(gate_dtype)
        gate.message_gate_proj.to(gate_dtype)
        calls["n"] = 0
        with (
            patch.object(_FusedGateInput, "apply", counting(_FusedGateInput)),
            patch.object(_FusedGateMix, "apply", counting(_FusedGateMix)),
        ):
            fused = fwd_bwd(gate)
        assert calls["n"] == 2, "the patched gate did not take both kernel pairs on CUDA"
        with patch.object(inkling2_family, "fused_message_gate_enabled", lambda: False):
            eager = fwd_bwd(gate)
        assert not torch.equal(eager[0], hidden), "premise: the gates move the hidden states"
        _assert_close(fused, eager, tol, f"patched gate {down_dtype}/{gate_dtype}")


@gpu_test_main(exact_world_size=1, prefix="message_gate", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for dtype, tol in DTYPE_TOLS:
        for width in WIDTHS:
            for n in ROW_COUNTS:
                for strided in (True, False):
                    record_check(
                        checks,
                        f"kernels_match_eager[{dtype}-W{width}-N{n}-{'strided' if strided else 'contig'}]",
                        lambda: test_kernels_match_eager(dtype, tol, width, n, strided),
                    )
    record_check(checks, "a_dropped_gradient_term_fails", test_a_dropped_gradient_term_fails)
    record_check(checks, "runs_are_bit_identical", test_runs_are_bit_identical)
    record_check(
        checks,
        "patched_gate_takes_the_kernels_and_matches_eager",
        test_patched_gate_takes_the_kernels_and_matches_eager,
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
