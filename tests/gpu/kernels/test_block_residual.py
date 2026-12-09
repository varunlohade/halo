#!/usr/bin/env python
"""Inkling 2's fused block and message attention residual kernels match the eager maths, forward and backward, and the
patched forwards take them on CUDA. Each case drives the backward with a fixed random upstream gradient, so every term
of the gradient carries its real scale."""

from unittest.mock import patch

import torch
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopMessageAttentionResidual

from halo.kernels.block_residual import _FusedBlockResidual, block_residual_eager, fused_block_residual
from halo.models.families import inkling2 as inkling2_family
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import max_abs_rel_err

EPS = 1e-6
# Inkling-2-Mini's width, a width past two column chunks, and one under a warp.
WIDTHS = (2304, 2500, 5)
# No block yet (the first layer), one, and the deepest stack Mini's loop reaches.
BLOCK_COUNTS = (0, 1, 9)
# The block residual's one query, the attention input's three, and the loop's four messages.
QUERY_COUNTS = (1, 3, 4)
# (blocks dtype, partial dtype, tolerance): fp32 throughout, bf16 states, and the decoder's bf16 blocks beside an fp32
# partial. The kernel sums in a different order than cuBLAS, ~1e-6 in fp32; bf16 rounds the gradient's store.
DTYPE_CASES = (
    (torch.float32, torch.float32, 2e-5),
    (torch.bfloat16, torch.bfloat16, 1e-2),
    (torch.bfloat16, torch.float32, 1e-2),
)


def _inputs(n_blocks, width, n_queries, blocks_dtype, partial_dtype, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    blocks = torch.randn(2, 37, n_blocks, width, generator=generator, device="cuda") * 3
    partial = torch.randn(2, 37, width, generator=generator, device="cuda")
    queries = torch.randn(n_queries, width, generator=generator, device="cuda")
    grad = torch.randn(2, 37, n_queries, width, generator=generator, device="cuda")
    return blocks.to(blocks_dtype), partial.to(partial_dtype), queries, grad


def _fwd_bwd(fn, blocks, partial, queries, grad, train_queries):
    blocks, partial = blocks.clone().requires_grad_(True), partial.clone().requires_grad_(True)
    queries = queries.clone().requires_grad_(train_queries)
    out = fn(blocks, partial, queries, EPS)
    out.backward(grad)
    return out.detach(), blocks.grad, partial.grad, queries.grad


def test_kernel_matches_eager(n_blocks, width, n_queries, blocks_dtype, partial_dtype, tol):
    blocks, partial, queries, grad = _inputs(n_blocks, width, n_queries, blocks_dtype, partial_dtype, seed=width)
    for train_queries in (False, True):
        fused = _fwd_bwd(fused_block_residual, blocks, partial, queries, grad, train_queries)
        eager = _fwd_bwd(block_residual_eager, blocks, partial, queries, grad, train_queries)
        assert fused[1].dtype == blocks_dtype and fused[2].dtype == partial_dtype
        pairs = list(zip(("out", "d_blocks", "d_partial"), fused[:3], eager[:3], strict=True))
        if train_queries and n_blocks:  # one state gives every weight 1, so the queries' true gradient is zero
            pairs.append(("d_queries", fused[3], eager[3]))
        for name, actual, reference in pairs:
            if reference.numel():
                rel = max_abs_rel_err(actual, reference)
                assert rel < tol, f"N={n_blocks} H={width} Q={n_queries} {blocks_dtype}: {name} rel err {rel:.2e}"
        if not train_queries:
            assert fused[3] is None


def test_a_dropped_gradient_term_fails():
    """The check above can tell: the gradient without the logits' term misses by far more than its tolerance."""
    blocks, partial, queries, grad = _inputs(4, 2304, 1, torch.float32, torch.float32, seed=1)
    eager = _fwd_bwd(block_residual_eager, blocks, partial, queries, grad, False)
    weights_only = blocks.clone().requires_grad_(True), partial.clone().requires_grad_(True)
    stacked = torch.cat([weights_only[0], weights_only[1].unsqueeze(-2)], dim=-2)
    normed = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + EPS)
    frozen_weights = (normed @ queries.T * 2304**-0.5).softmax(dim=-2).detach()
    (frozen_weights.transpose(-1, -2) @ normed).backward(grad)
    assert max_abs_rel_err(weights_only[0].grad, eager[1]) > 1e-3


def test_runs_are_bit_identical():
    blocks, partial, queries, grad = _inputs(5, 2304, 4, torch.bfloat16, torch.float32, seed=3)
    first = _fwd_bwd(fused_block_residual, blocks, partial, queries, grad, True)
    second = _fwd_bwd(fused_block_residual, blocks, partial, queries, grad, True)
    for a, b in zip(first, second, strict=True):
        assert torch.equal(a, b)


def test_patched_forwards_take_the_kernel_and_match_eager():
    block_module = Inkling2BlockAttentionResidual(Inkling2TextConfig(hidden_size=2304), num_queries=3).cuda()
    loop_config = Inkling2LoopTextConfig(hidden_size=2304)
    message_module = Inkling2LoopMessageAttentionResidual(loop_config).cuda()
    with torch.no_grad():
        block_module.query.normal_()
        message_module.query.normal_()
    blocks, partial, _, _ = _inputs(6, 2304, 1, torch.bfloat16, torch.float32, seed=4)
    calls = {"n": 0}
    real_apply = _FusedBlockResidual.apply

    def counting_apply(*args):
        calls["n"] += 1
        return real_apply(*args)

    with patch.object(_FusedBlockResidual, "apply", counting_apply):
        fused_block = torch.stack(inkling2_family._block_attention_residual_forward(block_module, blocks, partial), -2)
        fused_message = inkling2_family._message_attention_residual_forward(message_module, blocks, partial, 2)
    assert calls["n"] == 2, "the patched forwards did not take the kernel on CUDA"
    with patch.object(inkling2_family, "fused_block_residual_enabled", lambda: False):
        eager_block = torch.stack(inkling2_family._block_attention_residual_forward(block_module, blocks, partial), -2)
        eager_message = inkling2_family._message_attention_residual_forward(message_module, blocks, partial, 2)
    assert max_abs_rel_err(fused_block, eager_block) < 2e-5
    assert max_abs_rel_err(fused_message, eager_message) < 2e-5


@gpu_test_main(exact_world_size=1, prefix="block_residual", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for blocks_dtype, partial_dtype, tol in DTYPE_CASES:
        for n_blocks in BLOCK_COUNTS:
            for width in WIDTHS:
                for n_queries in QUERY_COUNTS:
                    record_check(
                        checks,
                        f"kernel_matches_eager[{blocks_dtype}/{partial_dtype}-N{n_blocks}-H{width}-Q{n_queries}]",
                        lambda: test_kernel_matches_eager(
                            n_blocks, width, n_queries, blocks_dtype, partial_dtype, tol
                        ),
                    )
    record_check(checks, "a_dropped_gradient_term_fails", test_a_dropped_gradient_term_fails)
    record_check(checks, "runs_are_bit_identical", test_runs_are_bit_identical)
    record_check(
        checks,
        "patched_forwards_take_the_kernel_and_match_eager",
        test_patched_forwards_take_the_kernel_and_match_eager,
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
