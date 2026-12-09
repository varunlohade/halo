#!/usr/bin/env python
"""Inkling 2's block attention residual: the eager oracle is the upstream module's maths, and the closed-form gradient
the kernel pair computes term for term is the oracle's autograd one. The Triton body is
`tests/gpu/kernels/test_block_residual.py`'s."""

import pytest
import torch
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual

from halo.kernels.block_residual import block_residual_closed_form, block_residual_eager
from tests.common.numerics import max_abs_rel_err

pytestmark = pytest.mark.cpu

EPS = 1e-6
# Both sides run in fp32, as upstream does: ~10x their measured worst disagreement (2.4e-6), and far below a gradient
# missing the logits' term (~1e-1).
FP32_REL_TOL = 3e-5


def _inputs(n_blocks: int, n_queries: int, width: int = 64):
    generator = torch.Generator().manual_seed(n_blocks * 10 + n_queries)
    blocks = torch.randn(2, 7, n_blocks, width, generator=generator) * 3
    partial = torch.randn(2, 7, width, generator=generator)
    queries = torch.randn(n_queries, width, generator=generator)
    grad = torch.randn(2, 7, n_queries, width, generator=generator)
    return blocks, partial, queries, grad


@pytest.mark.parametrize("n_queries", [1, 3])
def test_eager_oracle_is_the_upstream_module(n_queries):
    config = Inkling2TextConfig(hidden_size=64)
    config._attn_implementation = "eager"
    module = Inkling2BlockAttentionResidual(config, num_queries=n_queries)
    with torch.no_grad():
        module.query.normal_()
    blocks, partial, _, _ = _inputs(4, n_queries)
    reference = torch.stack(module(blocks, partial), -2)
    eps = getattr(module.norm, "variance_epsilon", getattr(module.norm, "eps", None))
    assert max_abs_rel_err(block_residual_eager(blocks, partial, module.query.view(-1, 64), eps), reference) < 1e-6


@pytest.mark.parametrize("n_blocks", [0, 1, 5])
@pytest.mark.parametrize("n_queries", [1, 3, 4])
def test_closed_form_gradient_is_autograds(n_blocks, n_queries):
    blocks, partial, queries, grad = _inputs(n_blocks, n_queries)
    leaves = [t.clone().requires_grad_(True) for t in (blocks, partial, queries)]
    block_residual_eager(*leaves, EPS).backward(grad)
    closed = block_residual_closed_form(blocks, partial, queries, EPS, grad)
    pairs = [(closed[1], leaves[1].grad)]
    if n_blocks:  # with one state every weight is 1 and the queries' gradient is zero
        pairs += [(closed[0], leaves[0].grad), (closed[2], leaves[2].grad)]
    for actual, reference in pairs:
        assert max_abs_rel_err(actual, reference) < FP32_REL_TOL


def test_the_check_sees_a_dropped_logits_term():
    blocks, partial, queries, grad = _inputs(4, 1)
    leaves = [t.clone().requires_grad_(True) for t in (blocks, partial)]
    stacked = torch.cat([leaves[0], leaves[1].unsqueeze(-2)], dim=-2)
    normed = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + EPS)
    weights = (normed @ queries.T * 64**-0.5).softmax(dim=-2).detach()
    (weights.transpose(-1, -2) @ normed).backward(grad)
    closed = block_residual_closed_form(blocks, partial, queries, EPS, grad)
    assert max_abs_rel_err(closed[0], leaves[0].grad) > 100 * FP32_REL_TOL


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
