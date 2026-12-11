#!/usr/bin/env python
"""Inkling 2's fused attention output gate kernels, forward and backward: every output lands within one rounding of the
float64 maths, as upstream's eager ops do, on contiguous and strided rows, with mixed dtypes and either input frozen,
and repeats bit for bit; a wrong gradient or a gate rounded before its product does not. The patched projection takes
the pair on CUDA, after the load-time warm-up a LoRA step compiles nothing more, and autocast keeps upstream's ops.
Each case drives the backward with a fixed random upstream gradient, so every term of the gradient carries its scale."""

from unittest.mock import patch

import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopGatedOutputProjection

from halo.kernels import output_gate
from halo.kernels.output_gate import (
    _FusedOutputGate,
    fused_output_gate,
    output_gate_closed_form,
    output_gate_eager,
)
from halo.models.families import inkling2 as inkling2_family
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import rounding_excess

# A width past one column tile, the widest narrow-tile launch, and an odd width under a warp.
WIDTHS = (2304, 1024, 5)
ROW_COUNTS = (0, 1, 333, 4099)
# (attention output, gate logits) dtypes.
DTYPES = (
    (torch.bfloat16, torch.bfloat16),
    (torch.float32, torch.float32),
    (torch.bfloat16, torch.float32),
    (torch.float32, torch.bfloat16),
)
# (attention output, gate logits) gradients.
GRAD_SETS = ((True, True), (True, False), (False, True))
# fp32 roundings a path spends before its last one, in units of the values the fp32 ops produce.
FP32_SLACK = 8 * torch.finfo(torch.float32).eps


def _states(n, width, attn_dtype, logits_dtype, seed, strided=False):
    """An attention output, gate logits spread from the sigmoid's linear range into its saturation and an upstream
    gradient; ``strided``: both inputs sliced off a wider tensor."""
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def draw(scale, dtype):
        # Cast before slicing: ``.to`` of a strided slice returns a contiguous copy.
        wide = (torch.randn(n, 2 * width, generator=generator, device="cuda") * scale).to(dtype)
        return wide[:, 1 : width + 1] if strided else wide[:, :width].contiguous()

    grad = torch.randn(n, width, generator=generator, device="cuda").to(attn_dtype)
    return draw(1.0, attn_dtype), draw(4.0, logits_dtype), grad


def _fwd_bwd(fn, attn_output, logits, grad, needs=(True, True)):
    """The output and the gradients of both inputs, each None where it takes none. The leaves keep their strides: a
    clone of a strided slice would be contiguous."""
    leaves = [t.detach().requires_grad_(need) for t, need in zip((attn_output, logits), needs, strict=True)]
    out = fn(*leaves)
    out.backward(grad)
    return out.detach(), *(leaf.grad for leaf in leaves)


def _truth(attn_output, logits, grad):
    """``(float64 value, slack)`` of the output and of both gradients. The slack is relative to each value, but for the
    logits' gradient: its ``1 - s`` carries the gate's absolute rounding, whatever its own size."""
    attn_output, logits, grad = attn_output.double(), logits.double(), grad.double()
    gate = torch.sigmoid(logits)
    out, (d_attn, d_logits) = attn_output * gate, output_gate_closed_form(attn_output, logits, grad)
    return (
        (out, FP32_SLACK * out.abs()),
        (d_attn, FP32_SLACK * d_attn.abs()),
        (d_logits, FP32_SLACK * (grad * attn_output * gate).abs()),
    )


def _assert_within_rounding(values, truths, dtypes, label):
    for index, (value, (truth, slack), dtype) in enumerate(zip(values, truths, dtypes, strict=True)):
        if value is None:
            continue
        assert value.dtype == dtype and value.shape == truth.shape, f"{label}: output {index}"
        if value.numel():
            excess = rounding_excess(value, truth, slack)
            assert excess <= 0, f"{label}: output {index} is {excess:.2e} past one rounding of the float64 maths"


def test_kernels_land_within_one_rounding(attn_dtype, logits_dtype, width, n, strided, needs):
    attn_output, logits, grad = _states(n, width, attn_dtype, logits_dtype, seed=width + n, strided=strided)
    if strided and n > 1:
        assert logits.stride(0) == 2 * width and logits.storage_offset() == 1
    truths = _truth(attn_output, logits, grad)
    for name, fn in (("fused", fused_output_gate), ("eager", output_gate_eager)):
        values = _fwd_bwd(fn, attn_output, logits, grad, needs)
        assert [value is not None for value in values[1:]] == list(needs), f"{name}: an unneeded gradient was made"
        label = f"{name} {attn_dtype}/{logits_dtype} W{width} N{n}"
        _assert_within_rounding(values, truths, (attn_dtype, attn_dtype, logits_dtype), label)


def test_a_wrong_gradient_fails():
    """The check above can tell: the logits' gradient without its ``1 - s``, the two inputs' gradients exchanged, and
    the same maths with the gate rounded to bf16 before its products, each land past the rounding it allows."""
    dtype = torch.bfloat16
    attn_output, logits, grad = _states(333, 2304, dtype, dtype, seed=1)
    out_truth, d_attn_truth, d_logits_truth = _truth(attn_output, logits, grad)
    fused = _fwd_bwd(fused_output_gate, attn_output, logits, grad)
    a, g, gate = attn_output.float(), grad.float(), torch.sigmoid(logits.float())
    rounded = gate.to(dtype).float()
    wrong = {
        "no slope": ((g * a * gate).to(dtype), d_logits_truth),
        "exchanged attention": (fused[2], d_attn_truth),
        "exchanged logits": (fused[1], d_logits_truth),
        "bf16 gate": ((g * rounded).to(dtype), d_attn_truth),
        "bf16 gate in the output": ((a * rounded).to(dtype), out_truth),
    }
    for label, (value, (truth, slack)) in wrong.items():
        assert rounding_excess(value, truth, slack) > 0, f"{label}: the check did not see it"


def test_runs_are_bit_identical():
    states = _states(4099, 2304, torch.bfloat16, torch.bfloat16, seed=3, strided=True)
    for a, b in zip(_fwd_bwd(fused_output_gate, *states), _fwd_bwd(fused_output_gate, *states), strict=True):
        assert torch.equal(a, b)


def _compiled_binaries(kernel) -> int:
    return len(kernel.device_caches[torch.cuda.current_device()][0])


def _counting_gates():
    """``patch`` of the pair's ``apply`` that counts its calls."""
    return patch.object(_FusedOutputGate, "apply", wraps=_FusedOutputGate.apply)


class _Layer(nn.Module):
    """One gated output projection as an attention layer calls it, its attention output a projection of the input."""

    def __init__(self, heads: int):
        super().__init__()
        self.v_proj = nn.Linear(256, heads * 128, bias=False)
        self.o_proj = Inkling2LoopGatedOutputProjection(Inkling2LoopTextConfig(hidden_size=256), heads, 128)

    def forward(self, hidden_states):
        return self.o_proj(self.v_proj(hidden_states), hidden_states)


def test_a_lora_step_takes_the_kernels_and_compiles_nothing_after_the_warmup():
    """Adapters on ``o_proj.linear`` and ``v_proj``, every base weight frozen after the warm-up, the layer's input with
    a gradient (a layer above another) and without (the first layer); outputs and gradients match upstream's ops."""
    inkling2_family.apply_inkling2_patches()
    for heads in (8, 18):
        torch.manual_seed(0)
        layer = _Layer(heads).cuda().to(torch.bfloat16)
        kernels = (output_gate._output_gate_fwd_kernel, output_gate._output_gate_bwd_kernel)
        # Start from an empty cache so a variant the warm-up missed shows as a new entry.
        for kernel in kernels:
            kernel.device_caches.clear()
        inkling2_family.warm_output_gates(layer)
        warm = [_compiled_binaries(kernel) for kernel in kernels]
        lora = LoraConfig(r=4, target_modules=r".*(o_proj\.linear|v_proj)", init_lora_weights="gaussian")
        model = get_peft_model(layer, lora, autocast_adapter_dtype=False)
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if "lora_B" in name:
                    parameter.normal_(std=0.1)
        generator = torch.Generator(device="cuda").manual_seed(5)
        hidden = torch.randn(1, 333, 256, generator=generator, device="cuda").to(torch.bfloat16)
        grad = torch.randn(1, 333, 256, generator=generator, device="cuda").to(torch.bfloat16)

        def fwd_bwd(input_grad, model=model, hidden=hidden, grad=grad):
            model.zero_grad(set_to_none=True)
            leaf = hidden.clone().requires_grad_(input_grad)
            out = model(leaf)
            out.backward(grad)
            trained = {name: p.grad for name, p in model.named_parameters() if p.requires_grad}
            return {"out": out.detach(), "input": leaf.grad, **trained}

        for input_grad in (True, False):
            with _counting_gates() as gates:
                fused = fwd_bwd(input_grad)
            gates.assert_called_once()
            with patch.object(inkling2_family, "fused_output_gate_enabled", lambda: False), _counting_gates() as gates:
                eager = fwd_bwd(input_grad)
            gates.assert_not_called()
            assert len(fused) == 6, "premise: two adapters train"
            for name, reference in eager.items():
                if reference is None:
                    assert name == "input" and not input_grad and fused[name] is None
                    continue
                # An fp32 value within a few ulp of a bf16 midpoint rounds either way, and the linears sum those.
                error = (fused[name].double() - reference.double()).norm() / reference.double().norm()
                assert error < 2e-3, f"{heads} heads, input_grad={input_grad}: {name} differs by {error:.2e}"
        assert [_compiled_binaries(kernel) for kernel in kernels] == warm, "a step compiled a variant"


def test_autocast_runs_upstream_ops():
    """Under CUDA autocast the patched projection launches no kernel and returns upstream's result bit for bit."""
    inkling2_family.apply_inkling2_patches()
    torch.manual_seed(0)
    projection = Inkling2LoopGatedOutputProjection(Inkling2LoopTextConfig(hidden_size=256), 4, 64).cuda()
    attn_output, hidden = (torch.randn(1, 333, 256, device="cuda") for _ in range(2))
    upstream = inkling2_family.UPSTREAM_GATED_OUTPUT_PROJECTION_FORWARD
    with _counting_gates() as gates, torch.autocast("cuda", dtype=torch.bfloat16):
        assert torch.equal(projection(attn_output, hidden), upstream(projection, attn_output, hidden))
    gates.assert_not_called()


@gpu_test_main(exact_world_size=1, prefix="output_gate", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for attn_dtype, logits_dtype in DTYPES:
        for width in WIDTHS:
            for n in ROW_COUNTS:
                for strided in (True, False):
                    for needs in GRAD_SETS:
                        record_check(
                            checks,
                            f"kernels_land_within_one_rounding[{attn_dtype}-{logits_dtype}-W{width}-N{n}-"
                            f"{'strided' if strided else 'contig'}-{needs}]",
                            lambda: test_kernels_land_within_one_rounding(
                                attn_dtype, logits_dtype, width, n, strided, needs
                            ),
                        )
    record_check(checks, "a_wrong_gradient_fails", test_a_wrong_gradient_fails)
    record_check(checks, "runs_are_bit_identical", test_runs_are_bit_identical)
    record_check(
        checks,
        "a_lora_step_takes_the_kernels_and_compiles_nothing_after_the_warmup",
        test_a_lora_step_takes_the_kernels_and_compiles_nothing_after_the_warmup,
    )
    record_check(checks, "autocast_runs_upstream_ops", test_autocast_runs_upstream_ops)
    return {"checks": checks}


if __name__ == "__main__":
    run()
