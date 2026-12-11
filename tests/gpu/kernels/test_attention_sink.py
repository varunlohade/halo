#!/usr/bin/env python
"""Inkling 2's fused attention sink kernels are the fp64 truth to within one rounding at each output's dtype, forward
and backward, on contiguous states, on the rows cut from a padded batch and on the transposed sinks a layer hands over,
with queries no key reaches (``lse`` -inf); a wrong gradient fails that check; repeat runs are bit-identical;
``inkling2_relative_flex`` takes the pair once each way, matches its eager tail and compiles nothing after the
load-time warm-up."""

from unittest.mock import patch

import torch

from halo.kernels import attention_sink
from halo.kernels.attention_sink import (
    attention_sink_closed_form,
    fused_attention_sink,
    warm_attention_sink_kernels,
)
from halo.models.attention import inkling2_relative_flex
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import max_abs_rel_err

# Inkling 2's 24 heads of 128; an odd width that masks a partial tile.
SHAPES = ((24, 128), (3, 5))
BATCH_TOKENS = ((1, 0), (1, 1), (1, 333), (1, 8192), (3, 333))
LAYOUTS = ("contiguous", "layer")
# One rounding to each dtype, relative to the value.
ROUNDING = {torch.bfloat16: 2.0**-8, torch.float32: 2.0**-24}
# The fp32 arithmetic before it: ``lse - sink`` up to about 30, its exponential and a head vector's sum, relative to the
# sum's terms; and ``1 - share``, which keeps fp32's absolute precision where the share nears 1.
FP32_SLACK = 1e-5
COMPLEMENT_SLACK = 2.0**-22


def _states(batch, tokens, heads, width, layout, sinks_dtype, seed):
    """bf16 ``attended``, fp32 ``lse``, ``sinks`` and a bf16 gradient of the output. ``lse`` is -inf, and ``attended``
    zero, at the first two tokens of the last row. ``layer``: the first ``tokens`` of a longer padded row, and sinks
    transposed out of their ``[batch, tokens, heads]`` projection."""
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def draw(*shape):
        return torch.randn(*shape, generator=generator, device="cuda")

    span = tokens + 11 if layout == "layer" else tokens
    attended, lse = draw(batch, heads, span, width).bfloat16(), draw(batch, heads, span) * 4
    attended[-1, :, :2] = 0
    lse[-1, :, :2] = -torch.inf
    sinks = (draw(batch, tokens, heads) * 2).to(sinks_dtype)
    sinks = sinks.transpose(1, 2) if layout == "layer" else sinks.reshape(batch, heads, tokens)
    grad = draw(batch, tokens, heads, width).bfloat16()
    return attended[:, :, :tokens], lse[:, :, :tokens], sinks.unsqueeze(-1), grad


def _fwd_bwd(attended, lse, sinks, grad):
    leaves = [t.detach().requires_grad_() for t in (attended, lse, sinks)]
    out = fused_attention_sink(*leaves)
    return out.detach(), *torch.autograd.grad(out, leaves, grad)


def _truth(attended, lse, sinks, grad):
    attended, lse, sinks, grad = (t.double() for t in (attended, lse, sinks, grad))
    share = torch.sigmoid(lse - sinks.squeeze(-1))
    out = (attended * share.unsqueeze(-1)).transpose(1, 2)
    return out, *attention_sink_closed_form(attended, lse, sinks, grad)


def _fp32_errors(attended, lse, sinks, grad):
    """A bound on each output's fp32 error, before its cast."""
    out, d_attended, _, _ = _truth(attended, lse, sinks, grad)
    share = torch.sigmoid(lse.double() - sinks.double().squeeze(-1))
    terms = (grad.double().transpose(1, 2) * attended.double()).abs().sum(-1) * share
    d_lse = terms * (FP32_SLACK * (1 - share) + COMPLEMENT_SLACK)
    return FP32_SLACK * out.abs(), FP32_SLACK * d_attended.abs(), d_lse, d_lse.unsqueeze(-1)


def _assert_one_rounding_from(actual, states, label):
    names = ("output", "d_attended", "d_lse", "d_sinks")
    for name, got, truth, error in zip(names, actual, _truth(*states), _fp32_errors(*states), strict=True):
        assert got.shape == truth.shape, f"{label}: {name} {tuple(got.shape)}"
        assert torch.isfinite(got).all(), f"{label}: {name} is not finite"
        # 1e-30: fp32's smallest values, which a kernel may flush.
        excess = (got.double() - truth).abs() - (ROUNDING[got.dtype] * truth.abs() + error + 1e-30)
        assert not (excess > 0).any(), f"{label}: {name} misses fp64 by {excess.max().item():.2e} past one rounding"


def test_kernels_match_fp64(batch, tokens, heads, width, layout, sinks_dtype):
    states = _states(batch, tokens, heads, width, layout, sinks_dtype, seed=tokens + width)
    actual = _fwd_bwd(*states)
    assert [t.dtype for t in actual] == [torch.bfloat16, torch.bfloat16, torch.float32, sinks_dtype]
    _assert_one_rounding_from(actual, states, f"B{batch} T{tokens} {heads}x{width} {layout}")
    for unreached in (actual[0][-1, :2], *(grad[-1, :, :2] for grad in actual[1:])):
        assert (unreached == 0).all(), "a query with no key in reach gives no output and no gradient"


def test_a_wrong_gradient_fails():
    """The check above can tell: each gradient with one term of its formula wrong misses its one rounding."""
    states = _states(1, 333, 24, 128, "layer", torch.bfloat16, seed=1)
    attended, lse, sinks, grad = states
    good = _fwd_bwd(*states)
    _assert_one_rounding_from(good, states, "premise")
    share = torch.sigmoid(lse - sinks.squeeze(-1).float())
    no_slope = (grad.transpose(1, 2).float() * attended.float()).sum(-1)
    wrong = {
        "the incoming gradient unscaled": (good[0], grad.transpose(1, 2), *good[2:]),
        "the normalizer's gradient without the sigmoid's slope": (*good[:2], no_slope, good[3]),
        "the normalizer's gradient missing (1 - share)": (*good[:2], no_slope * share, good[3]),
        "the sinks' gradient unnegated": (*good[:3], -good[3]),
        "the output without its transpose": (
            good[0].transpose(1, 2).reshape(good[0].shape),
            *good[1:],
        ),
    }
    for label, outputs in wrong.items():
        try:
            _assert_one_rounding_from(outputs, states, label)
        except AssertionError:
            continue
        raise AssertionError(f"the check passed {label}")


def test_runs_are_bit_identical():
    states = _states(3, 333, 24, 128, "layer", torch.bfloat16, seed=3)
    for a, b in zip(_fwd_bwd(*states), _fwd_bwd(*states), strict=True):
        assert torch.equal(a, b)


def _attention_outputs_and_gradients(batch, tokens, frozen):
    """One bf16 ``inkling2_relative_flex`` call at 24 query and 8 KV heads of 128 on a layer's layouts, the last row's
    first seven tokens padding."""
    generator = torch.Generator(device="cuda").manual_seed(tokens)
    shapes = {
        "query": (batch, tokens, 24, 128),
        "key": (batch, tokens, 8, 128),
        "value": (batch, tokens, 8, 128),
        "bias": (batch, 24, tokens, 64),
        "sinks": (batch, tokens, 24),
    }
    leaves = {
        name: torch.randn(shape, generator=generator, device="cuda").bfloat16().requires_grad_(name not in frozen)
        for name, shape in shapes.items()
    }
    attention_mask = torch.ones(batch, tokens, dtype=torch.long, device="cuda")
    attention_mask[-1, :7] = 0
    out, _ = inkling2_relative_flex.inkling2_relative_flex_attention(
        None,
        *(leaves[name].transpose(1, 2) for name in ("query", "key", "value")),
        attention_mask,
        128**-0.5,
        position_bias=leaves["bias"],
        sinks=leaves["sinks"].transpose(1, 2).unsqueeze(-1),
    )
    out.backward(torch.randn(out.shape, generator=generator, device="cuda").to(out.dtype))
    return out.detach(), *(leaf.grad for name, leaf in leaves.items() if name not in frozen)


def _binaries() -> list[int]:
    kernels = (attention_sink._sink_fwd_kernel, attention_sink._sink_bwd_kernel)
    return [len(kernel.device_caches[torch.cuda.current_device()][0]) for kernel in kernels]


def test_the_attention_takes_the_pair_and_compiles_nothing_after_the_warmup():
    for kernel in (attention_sink._sink_fwd_kernel, attention_sink._sink_bwd_kernel):
        kernel.device_caches.clear()
    warm_attention_sink_kernels(torch.device("cuda", 0), torch.bfloat16, torch.bfloat16, 24, 128)
    warmed = _binaries()
    assert warmed == [1, 3], f"premise: one forward binary and one per set of gradients, got {warmed}"
    for batch, tokens in ((1, 77), (1, 333), (1, 1024), (3, 200)):
        for frozen in ((), ("sinks",), ("query", "key", "value", "bias")):
            label = f"B{batch} T{tokens} frozen={frozen}"
            apply = attention_sink._FusedAttentionSink.apply
            with patch.object(attention_sink._FusedAttentionSink, "apply", wraps=apply) as pair:
                fused = _attention_outputs_and_gradients(batch, tokens, frozen)
            pair.assert_called_once()
            assert pair.call_args.args[0].dtype == torch.bfloat16
            with patch.object(inkling2_relative_flex, "fused_attention_sink_enabled", lambda: False):
                eager = _attention_outputs_and_gradients(batch, tokens, frozen)
            for index, (actual, expected) in enumerate(zip(fused, eager, strict=True)):
                assert actual.dtype == expected.dtype and torch.isfinite(actual).all(), f"{label}: {index}"
                rel = max_abs_rel_err(actual, expected)
                assert rel < 1e-2, f"{label}: {index} rel err {rel:.2e}"
    assert _binaries() == warmed, "a call compiled a variant the warm-up missed"


@gpu_test_main(exact_world_size=1, prefix="attention_sink", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for heads, width in SHAPES:
        for batch, tokens in BATCH_TOKENS:
            for layout in LAYOUTS:
                for sinks_dtype in (torch.bfloat16, torch.float32):
                    record_check(
                        checks,
                        f"kernels_match_fp64[B{batch}-T{tokens}-{heads}x{width}-{layout}-{sinks_dtype}]",
                        lambda: test_kernels_match_fp64(batch, tokens, heads, width, layout, sinks_dtype),
                    )
    record_check(checks, "a_wrong_gradient_fails", test_a_wrong_gradient_fails)
    record_check(checks, "runs_are_bit_identical", test_runs_are_bit_identical)
    record_check(
        checks,
        "the_attention_takes_the_pair_and_compiles_nothing_after_the_warmup",
        test_the_attention_takes_the_pair_and_compiles_nothing_after_the_warmup,
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
