"""The compact relative logits of ``inkling2_relative_flex``: born contiguous ``[batch, heads, q_len, rel_extent]``,
with the values and gradients of the token-major product they replace and no logits-sized copy forward or backward."""

from __future__ import annotations

import copy

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

BATCH, LENGTH = 2, 40
COPIES = (torch.ops.aten.copy_.default, torch.ops.aten.clone.default, torch.ops.aten._to_copy.default)


class _Copies(TorchDispatchMode):
    """The element count of every tensor a copy op writes."""

    def __init__(self):
        super().__init__()
        self.sizes: list[int] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if func in COPIES:
            self.sizes.append(out.numel())
        return out


def _token_major_logits(module, hidden_states, position_ids):
    """The product the patch emitted before: a transposed view of ``[batch, q_len, heads, rel_extent]``."""
    relative_states = module.linear(hidden_states).view(*hidden_states.shape[:-1], module.num_heads, -1)
    relative_states = module.norm(relative_states, position_ids)
    return (relative_states @ module.proj).transpose(1, 2)


def _head_major_logits(module, hidden_states, position_ids):
    distance = torch.zeros((), dtype=torch.long).expand(LENGTH, LENGTH)
    return module(hidden_states, distance, position_ids)


def _run(module, logits_fn, hidden_states, position_ids, grad_output):
    module.zero_grad()
    leaf = hidden_states.clone().requires_grad_()
    copies = _Copies()
    with copies:
        logits = logits_fn(module, leaf, position_ids)
        logits.backward(grad_output)
    grads = {"hidden_states": leaf.grad, **{name: p.grad.clone() for name, p in module.named_parameters()}}
    return logits.detach(), grads, copies.sizes


def _reduction_terms(module, hidden_states, position_ids, grad_output) -> dict[str, torch.Tensor]:
    """In float64, the unreduced terms each token-summed gradient adds up: ``proj``'s products ``[b, q, h, d, r]`` and
    ``norm.scale``'s per-token contributions ``[b, q, h, d]``, read off a scale broadcast to every token."""
    reference = copy.deepcopy(module).double()
    scale = reference.norm.scale.detach()
    reference.norm.scale = torch.nn.Parameter(scale.expand(*hidden_states.shape[:-1], *scale.shape).clone())
    hidden64 = hidden_states.double()
    states = reference.linear(hidden64).view(*hidden64.shape[:-1], reference.num_heads, -1)
    states = reference.norm(states, position_ids)
    grad64 = grad_output.double()
    (states @ reference.proj).transpose(1, 2).backward(grad64)
    products = states.detach()[..., None] * grad64.transpose(1, 2)[..., None, :]
    return {"proj": products.flatten(0, 2), "norm.scale": reference.norm.scale.grad.flatten(0, 1)}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("family", ["inkling2_text", "inkling2_loop_text"])
def test_the_head_major_logits_match_the_token_major_product_without_a_logits_sized_copy(family, dtype):
    apply_inkling2_patches()
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family]).to(dtype)
    module = model.model.layers[0].self_attn.relative_position_bias
    module.emits_compact_logits = True
    generator = torch.Generator().manual_seed(1)
    hidden_states = torch.randn(BATCH, LENGTH, model.config.hidden_size, generator=generator).to(dtype)
    position_ids = torch.arange(LENGTH).unsqueeze(0).expand(BATCH, -1)
    shape = (BATCH, module.num_heads, LENGTH, module.rel_extent)
    # Contiguous, as FlexAttention's split backward hands it over.
    grad_output = torch.randn(shape, generator=generator).to(dtype)

    old, old_grads, old_copies = _run(module, _token_major_logits, hidden_states, position_ids, grad_output)
    new, new_grads, new_copies = _run(module, _head_major_logits, hidden_states, position_ids, grad_output)

    logits_size = BATCH * module.num_heads * LENGTH * module.rel_extent
    assert new.shape == shape and new.is_contiguous()
    assert max(old_copies) == logits_size, "the token-major product's backward copies its gradient"
    assert max(new_copies) < logits_size, new_copies

    # Each logit and each gradient upstream of the product reduces the same terms in the same order.
    assert torch.equal(new, old)
    for name, grad in old_grads.items():
        if name not in ("proj", "norm.scale"):
            assert torch.equal(new_grads[name], grad), name

    # proj's and norm.scale's gradients sum over the tokens, now in another order, so each matches the old one within
    # the rounding of two orders of the same fp32-accumulated sum: gamma_N times the sum of the terms' magnitudes each,
    # 2**-6 over for the terms' own rounding, plus half an ulp of the output dtype on each result.
    rounding = torch.finfo(dtype).eps / 2
    for name, terms in _reduction_terms(module, hidden_states, position_ids, grad_output).items():
        count = terms.shape[0]
        gamma = count * 2.0**-24 / (1 - count * 2.0**-24)
        old_grad, new_grad = old_grads[name].double(), new_grads[name].double()
        bound = 2 * gamma * (1 + 2.0**-6) * terms.abs().sum(0) + rounding * (old_grad.abs() + new_grad.abs())
        assert ((new_grad - old_grad).abs() <= bound).all(), name


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
