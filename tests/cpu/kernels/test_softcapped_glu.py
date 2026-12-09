#!/usr/bin/env python
"""Inkling's softcapped SwiGLU: the eager oracle is the upstream module op for op, the closed-form gradient the kernel
pair computes is the oracle's autograd one, and the family patch installs the fused forward on both modeling copies
while CPU tensors keep upstream's result bit for bit. The Triton body is `tests/gpu/kernels/test_softcapped_glu.py`'s."""

import pytest
import torch
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2.modeling_inkling2 import Inkling2SoftcappedSwiGLU
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopSoftcappedSwiGLU

from halo.kernels.softcapped_glu import softcapped_silu_mul_eager
from halo.models.families import inkling2 as inkling2_family
from tests.common.numerics import max_abs_rel_err

pytestmark = pytest.mark.cpu

# The release's caps, and a pair inside the inputs' scale, where a dropped or swapped cap moves every output.
CAPS = ((4.0, 25.0), (0.5, 0.3))
# The oracle computes in fp32 as upstream does: ~6x its measured worst error against the fp64 closed form (3.1e-7),
# and ~1e5x below a gradient missing the sigmoid-derivative term (~0.2).
FP32_REL_TOL = 2e-6
_MODULES = (
    pytest.param(Inkling2SoftcappedSwiGLU, Inkling2TextConfig, id="inkling2"),
    pytest.param(Inkling2LoopSoftcappedSwiGLU, Inkling2LoopTextConfig, id="inkling2_loop"),
)


def _halves(dtype: torch.dtype, n: int = 64, width: int = 48) -> tuple[torch.Tensor, torch.Tensor]:
    """Magnitudes spread log-normally over ~0.01 to ~1000, so at every cap pair each tanh is linear on some elements
    and saturated on others."""
    generator = torch.Generator().manual_seed(0)
    gate, up = (
        torch.randn(n, width, generator=generator, dtype=torch.float64)
        * torch.exp(2 * torch.randn(n, width, generator=generator, dtype=torch.float64))
        for _ in range(2)
    )
    return gate.to(dtype), up.to(dtype)


def _closed_form(gate, up, gate_softcap, up_softcap, dout, drop_sigmoid_term=False):
    """The Triton body's forward and backward, written out apart from the oracle."""
    tanh_gate, tanh_up = torch.tanh(gate / gate_softcap), torch.tanh(up / up_softcap)
    s = torch.sigmoid(gate)
    activated = tanh_gate * gate_softcap * s
    up_c = tanh_up * up_softcap
    sigmoid_term = 0.0 if drop_sigmoid_term else activated * (1.0 - s)
    dgate = dout * up_c * ((1.0 - tanh_gate * tanh_gate) * s + sigmoid_term)
    dup = dout * activated * (1.0 - tanh_up * tanh_up)
    return activated * up_c, dgate, dup


def _module(module_cls, config_cls, caps):
    config = config_cls(mlp_gate_softcap=caps[0], mlp_up_softcap=caps[1])
    return module_cls(config)


@pytest.mark.parametrize("module_cls,config_cls", _MODULES)
@pytest.mark.parametrize("caps", CAPS)
@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_oracle_is_the_upstream_module(module_cls, config_cls, caps, dtype):
    module = _module(module_cls, config_cls, caps)
    gate, up = _halves(dtype)
    upstream = inkling2_family.UPSTREAM_SOFTCAPPED_SWIGLU_FORWARD(module, gate, up)
    assert torch.equal(softcapped_silu_mul_eager(gate, up, *caps), upstream)


@pytest.mark.parametrize("caps", CAPS)
def test_closed_form_gradient_is_the_oracles(caps):
    gate, up = _halves(torch.float64)
    dout = torch.randn(gate.shape, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    gate_ref, up_ref = gate.clone().requires_grad_(True), up.clone().requires_grad_(True)
    out = softcapped_silu_mul_eager(gate_ref, up_ref, *caps)
    out.backward(dout)
    closed_out, dgate, dup = _closed_form(gate, up, *caps, dout)
    assert max_abs_rel_err(closed_out, out.detach()) < FP32_REL_TOL
    assert max_abs_rel_err(dgate, gate_ref.grad) < FP32_REL_TOL
    assert max_abs_rel_err(dup, up_ref.grad) < FP32_REL_TOL
    _, broken, _ = _closed_form(gate, up, *caps, dout, drop_sigmoid_term=True)
    assert max_abs_rel_err(broken, gate_ref.grad) > 1e-2


@pytest.mark.parametrize("module_cls,config_cls", _MODULES)
def test_patch_installs_the_fused_forward_and_keeps_cpu_upstream(module_cls, config_cls):
    inkling2_family.apply_inkling2_patches()
    # The patched forward wraps this class's own upstream forward, not the other modeling copy's.
    assert module_cls.forward.__wrapped__.__qualname__ == f"{module_cls.__name__}.forward"
    module = _module(module_cls, config_cls, CAPS[0])
    gate, up = _halves(torch.bfloat16)
    assert torch.equal(module(gate, up), softcapped_silu_mul_eager(gate, up, *CAPS[0]))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
