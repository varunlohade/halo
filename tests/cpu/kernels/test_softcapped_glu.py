#!/usr/bin/env python
"""Inkling's softcapped SwiGLU on the fused GLU kernel pair: the eager oracle is the upstream module op for op, the
kernel body's closed-form gradient is the oracle's autograd one, and both Inkling EP layers latch the combine at their
own caps. The Triton body is `tests/gpu/kernels/test_fused_glu.py`'s."""

import pytest
import torch
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2.modeling_inkling2 import Inkling2SoftcappedSwiGLU, Inkling2SparseMoeBlock
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopSoftcappedSwiGLU,
    Inkling2LoopSparseMoeBlock,
)

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer, EPInkling2MoELayer
from halo.kernels import fused_glu
from halo.kernels.fused_glu import GluCombine, resolve_softcapped_glu_mul, softcapped_silu_mul_eager
from tests.common.fake_cuda import CudaLike
from tests.common.inkling2 import TINY_INKLING2_TEXT
from tests.common.numerics import max_abs_rel_err
from tests.common.parallelism import single_process_ep_config

# The release's caps, and a pair inside the grid's scale, where a dropped or swapped cap moves every output.
CAPS = ((4.0, 25.0), (0.5, 0.3))
# The oracle computes in fp32 as upstream does: ~6x its measured worst error against the fp64 closed form (3.1e-7),
# and ~1e5x below a backward missing the sigmoid-derivative term (0.2).
FP32_REL_TOL = 2e-6
_MODULES = (
    pytest.param(Inkling2SoftcappedSwiGLU, Inkling2TextConfig, id="inkling2"),
    pytest.param(Inkling2LoopSoftcappedSwiGLU, Inkling2LoopTextConfig, id="inkling2_loop"),
)
_LAYERS = (
    pytest.param(EPInkling2MoELayer, Inkling2SparseMoeBlock, Inkling2TextConfig, id="inkling2"),
    pytest.param(EPInkling2LoopMoELayer, Inkling2LoopSparseMoeBlock, Inkling2LoopTextConfig, id="inkling2_loop"),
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


def _kernel_math(
    gate: torch.Tensor, up: torch.Tensor, gate_softcap: float, up_softcap: float, dout: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The Triton body's forward and closed-form backward, in fp64; deliberately not written through the oracle."""
    tanh_gate, tanh_up = torch.tanh(gate / gate_softcap), torch.tanh(up / up_softcap)
    s = torch.sigmoid(gate)
    activated = tanh_gate * gate_softcap * s
    up_c = tanh_up * up_softcap
    dgate = dout * up_c * ((1.0 - tanh_gate * tanh_gate) * s + activated * (1.0 - s))
    dup = dout * activated * (1.0 - tanh_up * tanh_up)
    return activated * up_c, dgate, dup


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("caps", CAPS)
@pytest.mark.parametrize(("module_cls", "config_cls"), _MODULES)
def test_the_oracle_is_the_upstream_activation_bit_for_bit(module_cls, config_cls, caps, dtype):
    """The CPU and ``HALO_FUSED_GLU=0`` path runs the oracle in place of the module, so any difference trains another
    model."""
    module = module_cls(config_cls(mlp_gate_softcap=caps[0], mlp_up_softcap=caps[1]))
    gate, up = _halves(dtype)
    assert torch.equal(softcapped_silu_mul_eager(gate, up, *caps), module(gate, up))


@pytest.mark.parametrize("caps", CAPS)
def test_kernel_body_reproduces_the_oracles_output_and_gradients(caps):
    """The fp64 closed form against autograd through the fp32 oracle, under a fixed random upstream gradient: under
    ``sum(out**2)`` a saturated tanh's near-zero gradient would pass any closed form."""
    gate, up = _halves(torch.float64)
    dout = torch.randn(gate.shape, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    out, dgate, dup = _kernel_math(gate, up, *caps, dout=dout)
    eager_gate, eager_up = gate.clone().requires_grad_(True), up.clone().requires_grad_(True)
    eager_out = softcapped_silu_mul_eager(eager_gate, eager_up, *caps)
    eager_out.backward(dout)
    assert dgate.abs().max() > 1e-2 and dup.abs().max() > 1e-2
    errors = [max_abs_rel_err(out, eager_out), max_abs_rel_err(dgate, eager_gate.grad)]
    errors.append(max_abs_rel_err(dup, eager_up.grad))
    assert max(errors) < FP32_REL_TOL, f"rel fwd/dgate/dup = {errors}"


class _RecordedKernel:
    def __init__(self):
        self.calls: list[GluCombine] = []

    def apply(self, *args) -> torch.Tensor:
        *tensors, combine = args
        self.calls.append(combine)
        gate, up = tensors if len(tensors) == 2 else tensors[0].chunk(2, dim=-1)
        gate, up = gate.as_subclass(torch.Tensor), up.as_subclass(torch.Tensor)
        return _kernel_math(gate, up, combine.gate_softcap, combine.up_softcap, dout=torch.ones_like(gate))[0]


@pytest.mark.parametrize("caps", CAPS)
def test_both_forms_hand_the_kernel_the_softcapped_activation_at_its_caps(caps, monkeypatch):
    """The kernel tells the combines apart only by this tuple, so a wrong constexpr or a swapped cap still returns a
    plausible tensor."""
    separate, packed = _RecordedKernel(), _RecordedKernel()
    monkeypatch.setattr(fused_glu, "_FusedGLU", separate)
    monkeypatch.setattr(fused_glu, "_FusedPackedGLU", packed)
    gate, up = _halves(torch.float64)
    combine = GluCombine.softcapped_silu(*caps)
    out = combine(gate.as_subclass(CudaLike), up.as_subclass(CudaLike))
    packed_out = combine.packed(torch.cat([gate, up], dim=-1).as_subclass(CudaLike))
    expected = GluCombine(fused_glu._SOFTCAPPED_SILU, gate_softcap=caps[0], up_softcap=caps[1])
    assert separate.calls == packed.calls == [expected]
    assert combine.name == "softcapped_silu"
    assert max_abs_rel_err(out, softcapped_silu_mul_eager(gate, up, *caps)) < FP32_REL_TOL
    torch.testing.assert_close(packed_out, out, rtol=0, atol=0)


@pytest.mark.parametrize("caps", CAPS)
@pytest.mark.parametrize(("module_cls", "config_cls"), _MODULES)
def test_the_resolver_fuses_only_the_activation_it_reproduces(module_cls, config_cls, caps):
    """At its own caps the module latches the kernel; at swapped caps it keeps its own forward."""
    module = module_cls(config_cls(mlp_gate_softcap=caps[0], mlp_up_softcap=caps[1]))
    assert resolve_softcapped_glu_mul(module.forward, *caps) == GluCombine.softcapped_silu(*caps)
    assert resolve_softcapped_glu_mul(module.forward, caps[1], caps[0]) == module.forward


@pytest.mark.parametrize(("layer_cls", "block_cls", "config_cls"), _LAYERS)
def test_each_inkling_ep_layer_latches_the_kernel_at_its_configured_caps(layer_cls, block_cls, config_cls):
    """Without the latch every expert runs the eager fp32 chain; at the wrong caps it trains another model."""
    caps = CAPS[1]
    block = block_cls(config_cls(**TINY_INKLING2_TEXT, mlp_gate_softcap=caps[0], mlp_up_softcap=caps[1]))
    layer = layer_cls(block, single_process_ep_config(TINY_INKLING2_TEXT["n_routed_experts"])).cpu()
    assert layer._fused_glu_mul == GluCombine.softcapped_silu(*caps)
    assert layer._glu_combine_name() == "softcapped_silu"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
