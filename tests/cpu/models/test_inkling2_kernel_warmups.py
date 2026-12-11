#!/usr/bin/env python
"""Load-time kernel warm-ups of Inkling 2: the family patch registers them, ``finalize_loaded_model`` runs them over
the loaded model, and each warms the layouts read off that model's modules, skipping the knob off, a non-CUDA module
and a model without the modules; each kernel warm-up runs every operand layout and block count a step selects, forward
and backward. The kernels themselves run in ``tests/gpu/kernels``."""

import re

import pytest
import torch
from peft import LoraConfig, get_peft_model

from halo.kernels import block_residual, l2_clip, message_gate, output_gate, short_convolution, softcapped_glu
from halo.model_loading import finalization
from halo.model_loading.finalization import finalize_loaded_model
from halo.models import kernel_warmups
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.families import inkling2 as inkling2_family
from tests.common.inkling2 import TINY_INKLING2_TEXT
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

CUDA = torch.device("cuda", 0)
HIDDEN = TINY_INKLING2_TEXT["hidden_size"]
EXPERT_WIDTH = TINY_INKLING2_TEXT["moe_intermediate_size"]
# Sliding layers read one query, full-attention layers three, Mini's message read four.
QUERY_COUNTS = (1, 3, 4)
GATE_RANK = 8
# Static convolutions run after each sublayer at the hidden width and on a sliding layer's K/V (2 heads of 32); the
# dynamic ones on a full layer's K/V. Upstream's default kernel size.
CONVOLUTION_WIDTHS = (HIDDEN, 64)
KV_HEADS = 2
KERNEL_SIZE = 4


@pytest.fixture(autouse=True)
def _registered_warmups(monkeypatch):
    monkeypatch.setattr(kernel_warmups, "_warmups", [])
    inkling2_family.apply_inkling2_patches()


@pytest.fixture
def mini():
    return tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).to(torch.bfloat16)


def _on_cuda(monkeypatch, layouts_name):
    """The model's own layouts, moved to a CUDA device the host does not have."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(finalization, "apply_fla_launch_options", lambda: None)
    real = getattr(inkling2_family, layouts_name)
    monkeypatch.setattr(
        inkling2_family, layouts_name, lambda model: {(CUDA, *layout[1:]) for layout in real(model)}
    )  # fmt: skip


@pytest.fixture
def glu_warmed(monkeypatch):
    calls = []
    _on_cuda(monkeypatch, "softcapped_glu_layouts")
    monkeypatch.setattr(inkling2_family, "warm_softcapped_glu_kernels", lambda *arguments: calls.append(arguments))
    return calls


@pytest.fixture
def residual_warmed(monkeypatch):
    calls = []
    _on_cuda(monkeypatch, "attention_residual_layouts")
    monkeypatch.setattr(inkling2_family, "warm_block_residual_kernels", lambda *arguments: calls.append(arguments))
    return calls


@pytest.fixture
def gate_warmed(monkeypatch):
    calls = []
    _on_cuda(monkeypatch, "message_gate_layouts")
    monkeypatch.setattr(inkling2_family, "warm_message_gate_kernels", lambda *arguments: calls.append(arguments))
    return calls


@pytest.fixture
def clip_warmed(monkeypatch):
    calls = []
    _on_cuda(monkeypatch, "l2_clip_layouts")
    monkeypatch.setattr(inkling2_family, "warm_l2_clip_kernels", lambda *arguments: calls.append(arguments))
    return calls


@pytest.fixture
def output_gate_warmed(monkeypatch):
    calls = []
    _on_cuda(monkeypatch, "output_gate_layouts")
    monkeypatch.setattr(inkling2_family, "warm_output_gate_kernels", lambda *arguments: calls.append(arguments))
    return calls


@pytest.fixture
def convolution_warmed(monkeypatch):
    calls = []
    _on_cuda(monkeypatch, "short_convolution_layouts")
    _on_cuda(monkeypatch, "dynamic_short_convolution_layouts")
    monkeypatch.setattr(
        inkling2_family, "warm_short_convolution_kernels", lambda *arguments: calls.append(("static", *arguments))
    )
    monkeypatch.setattr(
        inkling2_family,
        "warm_dynamic_short_convolution_kernels",
        lambda *arguments: calls.append(("dynamic", *arguments)),
    )
    return calls


@pytest.fixture
def sink_warmed(monkeypatch, mini):
    calls = []
    mini.config._attn_implementation = INKLING2_RELATIVE_FLEX
    _on_cuda(monkeypatch, "attention_sink_layouts")
    monkeypatch.setattr(inkling2_family, "warm_attention_sink_kernels", lambda *arguments: calls.append(arguments))
    return calls


def test_the_family_patch_registers_each_warmup_once():
    inkling2_family.apply_inkling2_patches()
    assert kernel_warmups._warmups == [
        inkling2_family.warm_softcapped_glu,
        inkling2_family.warm_attention_residuals,
        inkling2_family.warm_message_gates,
        inkling2_family.warm_l2_clips,
        inkling2_family.warm_output_gates,
        inkling2_family.warm_short_convolutions,
        inkling2_family.warm_attention_sinks,
    ]


def test_finalizing_warms_the_softcapped_swiglu_at_the_experts_width_and_dtype(glu_warmed, mini):
    finalize_loaded_model(mini)
    assert glu_warmed == [(CUDA, torch.bfloat16, EXPERT_WIDTH)]


def test_finalizing_warms_every_residual_query_count_with_both_partial_dtypes(residual_warmed, mini):
    finalize_loaded_model(mini)
    eps = residual_warmed[0][-1]
    assert sorted(residual_warmed, key=str) == sorted(
        (
            (CUDA, torch.bfloat16, partial_dtype, n_queries, HIDDEN, eps)
            for n_queries in QUERY_COUNTS
            for partial_dtype in (torch.bfloat16, torch.float32)
        ),
        key=str,
    )


def test_an_fp32_model_warms_one_partial_dtype(residual_warmed):
    finalize_loaded_model(tiny_family_model(TINY_MOE_FAMILIES["inkling2_text"]))
    assert {call[1:3] for call in residual_warmed} == {(torch.float32, torch.float32)}
    assert len(residual_warmed) == len({call[3] for call in residual_warmed})


def test_finalizing_warms_each_gate_layout_at_every_hidden_and_message_stack(gate_warmed, mini):
    finalize_loaded_model(mini)
    eps = gate_warmed[0][2]
    # A gate reads one query of a sliding (1) or full-attention (3) block residual, and one of the four messages.
    assert gate_warmed == [(CUDA, HIDDEN, eps, *[torch.bfloat16] * 3, n_queries, 4) for n_queries in (1, 3)]


def test_a_gate_projection_pinned_to_fp32_warms_at_its_own_dtype(gate_warmed, mini):
    next(module for module in mini.modules() if hasattr(module, "message_gate_proj")).message_gate_proj.float()
    finalize_loaded_model(mini)
    assert {call[3:6] for call in gate_warmed} == {
        (torch.bfloat16, torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.bfloat16, torch.float32),
    }


def test_finalizing_warms_each_clip_at_its_states_scale_and_heads(clip_warmed, mini):
    """Sliding layers clip queries and relative states after a scale, full-attention layers after a scale and a log
    scale, and both clip their keys without one; each at the linear's dtype and its own heads and head dim."""
    finalize_loaded_model(mini)
    config = mini.config.get_text_config()
    clips = {
        (torch.bfloat16, scale_dtype, heads, width)
        for module in mini.modules()
        if hasattr(module, "linear") and hasattr(module, "norm")
        for scale_dtype, heads, width in [
            (module.norm.scale.dtype, *module.norm.scale.shape)
            if hasattr(module.norm, "scale")
            else (None, module.linear.weight.shape[0] // module.head_dim, module.head_dim)
        ]
        if "L2Clip" in type(module.norm).__name__
    }
    assert (None, config.num_key_value_heads, config.head_dim) in {call[2:] for call in clip_warmed}
    assert (torch.bfloat16, config.num_attention_heads, config.d_rel) in {call[2:] for call in clip_warmed}
    assert sorted(clip_warmed, key=str) == sorted(((CUDA, *clip) for clip in clips), key=str)


class _RecordedClip(torch.autograd.Function):
    """The kernel pair's contract in torch; each backward adds the variant it would launch to ``seen``: states dtype,
    scale dtype, heads, head dim, and whether the states and the scale take a gradient."""

    @staticmethod
    def forward(ctx, states, scale, threshold, seen):
        ctx.save_for_backward(states, scale)
        ctx.threshold, ctx.seen = threshold, seen
        return l2_clip.l2_clip_eager(states, scale, threshold)

    @staticmethod
    def backward(ctx, grad):
        states, scale = ctx.saved_tensors
        states_grad, scale_grad = ctx.needs_input_grad[:2]
        ctx.seen.add(
            (states.dtype, None if scale is None else scale.dtype, *states.shape[-2:], states_grad, scale_grad)
        )
        d_states, d_scale = l2_clip.l2_clip_closed_form(
            states.float(), None if scale is None else scale.float(), ctx.threshold, grad.float()
        )
        return (
            d_states.to(states.dtype) if states_grad else None,
            d_scale.to(scale.dtype) if scale_grad else None,
            None,
            None,
        )


def test_a_lora_run_steps_only_on_clip_variants_the_load_warmed(monkeypatch, mini):
    """The warm-up runs at load, while every scale trains; a LoRA run then freezes every base parameter and trains
    adapters on the attention linears, so a step's backward writes the states' gradient and not the scale's. Each
    variant that step launches must be one the warm-up compiled."""
    warmed, stepped = set(), set()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(finalization, "apply_fla_launch_options", lambda: None)
    layouts, warm = inkling2_family.l2_clip_layouts, l2_clip.warm_l2_clip_kernels
    monkeypatch.setattr(
        inkling2_family, "l2_clip_layouts", lambda model: {(CUDA, *item[1:]) for item in layouts(model)}
    )
    monkeypatch.setattr(
        inkling2_family, "warm_l2_clip_kernels", lambda device, *layout: warm(torch.device("cpu"), *layout)
    )
    monkeypatch.setattr(l2_clip, "fused_l2_clip", lambda *arguments: _RecordedClip.apply(*arguments, warmed))
    monkeypatch.setattr(inkling2_family, "fused_l2_clip", lambda *arguments: _RecordedClip.apply(*arguments, stepped))
    monkeypatch.setattr(inkling2_family, "_takes_fused_l2_clip", lambda states: True)
    scales = [module.scale for module in mini.modules() if "ScaledL2Clip" in type(module).__name__]
    assert scales and all(scale.requires_grad for scale in scales), "premise: the scales train at load"
    finalize_loaded_model(mini)
    for name, parameter in mini.named_parameters():
        parameter.requires_grad = name.endswith(("q_proj.linear.weight", "k_proj.linear.weight"))
    input_ids = torch.randint(0, TINY_INKLING2_TEXT["unpadded_vocab_size"], (1, 12))
    mini(input_ids=input_ids).logits.float().square().mean().backward()
    assert any(variant[1] is not None and not variant[5] for variant in stepped), "premise: a frozen scale ran"
    assert stepped <= warmed, f"variants a step launched that the warm-up did not compile: {stepped - warmed}"


def test_finalizing_warms_the_output_gate_at_the_projections_dtypes_and_width(output_gate_warmed, mini):
    next(module for module in mini.modules() if hasattr(module, "gate_proj")).gate_proj.float()
    finalize_loaded_model(mini)
    config = mini.config.get_text_config()
    width = config.num_attention_heads * config.head_dim
    assert sorted(output_gate_warmed, key=str) == [
        (CUDA, torch.bfloat16, logits_dtype, width) for logits_dtype in (torch.bfloat16, torch.float32)
    ]


class _RecordedOutputGate(torch.autograd.Function):
    """The kernel pair's contract in torch; each backward adds the variant it would launch to ``seen``: both dtypes,
    the width, and whether the attention output and the logits take a gradient."""

    @staticmethod
    def forward(ctx, attn_output, logits, seen):
        ctx.save_for_backward(attn_output, logits)
        ctx.seen = seen
        return output_gate.output_gate_eager(attn_output, logits)

    @staticmethod
    def backward(ctx, grad):
        attn_output, logits = ctx.saved_tensors
        needs = ctx.needs_input_grad[:2]
        ctx.seen.add((attn_output.dtype, logits.dtype, logits.shape[-1], *needs))
        grads = output_gate.output_gate_closed_form(attn_output.float(), logits.float(), grad.float())
        dtypes = (attn_output.dtype, logits.dtype)
        return *(g.to(dtype) if need else None for g, dtype, need in zip(grads, dtypes, needs, strict=True)), None


@pytest.mark.parametrize("target", ["q_proj.linear", "o_proj.linear"])
def test_a_lora_run_steps_only_on_output_gate_variants_the_load_warmed(monkeypatch, mini, target):
    """The warm-up runs at load, while every weight trains; a LoRA run then freezes every base weight and trains
    adapters on one attention linear. With it on ``q_proj.linear`` the first layer's gate logits take no gradient, its
    attention output does. Each variant that step launches must be one the warm-up compiled."""
    warmed, stepped = set(), set()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(finalization, "apply_fla_launch_options", lambda: None)
    layouts, warm = inkling2_family.output_gate_layouts, output_gate.warm_output_gate_kernels
    monkeypatch.setattr(
        inkling2_family, "output_gate_layouts", lambda model: {(CUDA, *item[1:]) for item in layouts(model)}
    )
    monkeypatch.setattr(
        inkling2_family, "warm_output_gate_kernels", lambda device, *layout: warm(torch.device("cpu"), *layout)
    )
    monkeypatch.setattr(output_gate, "fused_output_gate", lambda *args: _RecordedOutputGate.apply(*args, warmed))
    monkeypatch.setattr(inkling2_family, "fused_output_gate", lambda *args: _RecordedOutputGate.apply(*args, stepped))
    monkeypatch.setattr(inkling2_family, "_takes_fused_output_gate", lambda attn_output: True)
    finalize_loaded_model(mini)
    peft_model = get_peft_model(mini, LoraConfig(r=4, target_modules=rf".*self_attn\.{re.escape(target)}"))
    input_ids = torch.randint(0, TINY_INKLING2_TEXT["unpadded_vocab_size"], (1, 12))
    peft_model(input_ids=input_ids).logits.float().square().mean().backward()
    assert (torch.bfloat16, torch.bfloat16, HIDDEN, True, True) in stepped
    one_sided = (torch.bfloat16, torch.bfloat16, HIDDEN, True, False)
    assert (one_sided in stepped) == (target == "q_proj.linear"), stepped
    assert stepped <= warmed, f"variants a step launched that the warm-up did not compile: {stepped - warmed}"


def test_finalizing_warms_every_convolution_layout_at_the_run_dtype_and_fp32(convolution_warmed, mini):
    finalize_loaded_model(mini)
    expected = [
        ("static", CUDA, hidden_dtype, torch.bfloat16, width, KERNEL_SIZE)
        for width in sorted(CONVOLUTION_WIDTHS)
        for hidden_dtype in (torch.bfloat16, torch.float32)
    ]
    expected += [
        ("dynamic", CUDA, hidden_dtype, torch.bfloat16, torch.bfloat16, 64, KV_HEADS, KERNEL_SIZE)
        for hidden_dtype in (torch.bfloat16, torch.float32)
    ]
    assert sorted(convolution_warmed, key=str) == sorted(expected, key=str)


def test_an_fp32_model_warms_its_convolutions_at_one_state_dtype(convolution_warmed):
    finalize_loaded_model(tiny_family_model(TINY_MOE_FAMILIES["inkling2_text"]))
    assert {call[2:4] for call in convolution_warmed} == {(torch.float32, torch.float32)}
    assert {call[0] for call in convolution_warmed} == {"static", "dynamic"}


def test_finalizing_warms_each_attention_sink_at_its_heads_and_dtypes(sink_warmed, mini):
    # Sliding and full layers share the tiny config's heads; one layer's sinks stay fp32.
    next(module for module in mini.modules() if hasattr(module, "sink_proj")).sink_proj.float()
    finalize_loaded_model(mini)
    heads = (mini.config.num_attention_heads, mini.config.head_dim)
    assert sink_warmed == [
        (CUDA, torch.bfloat16, torch.bfloat16, *heads),
        (CUDA, torch.bfloat16, torch.float32, *heads),
    ]


@pytest.mark.parametrize(
    ("dtype", "attn_implementation"), [(torch.float32, INKLING2_RELATIVE_FLEX), (torch.bfloat16, "eager")]
)
def test_a_model_whose_attention_never_takes_the_fused_sink_warms_none(sink_warmed, mini, dtype, attn_implementation):
    mini.config._attn_implementation = attn_implementation
    finalize_loaded_model(mini.to(dtype))
    assert sink_warmed == []


@pytest.mark.parametrize(
    "switch",
    [
        "fused_softcapped_glu_enabled",
        "fused_block_residual_enabled",
        "fused_message_gate_enabled",
        "fused_l2_clip_enabled",
        "fused_output_gate_enabled",
        "fused_short_convolution_enabled",
        "fused_attention_sink_enabled",
    ],
    ids=["glu", "residual", "gate", "clip", "output_gate", "convolution", "sink"],
)
def test_a_knob_off_warms_nothing_of_its_kernel(
    glu_warmed,
    residual_warmed,
    gate_warmed,
    clip_warmed,
    output_gate_warmed,
    convolution_warmed,
    sink_warmed,
    mini,
    monkeypatch,
    switch,
):
    monkeypatch.setattr(inkling2_family, switch, lambda: False)
    finalize_loaded_model(mini)
    assert (glu_warmed == []) == (switch == "fused_softcapped_glu_enabled")
    assert (residual_warmed == []) == (switch == "fused_block_residual_enabled")
    assert (gate_warmed == []) == (switch == "fused_message_gate_enabled")
    assert (clip_warmed == []) == (switch == "fused_l2_clip_enabled")
    assert (output_gate_warmed == []) == (switch == "fused_output_gate_enabled")
    assert (convolution_warmed == []) == (switch == "fused_short_convolution_enabled")
    assert (sink_warmed == []) == (switch == "fused_attention_sink_enabled")


def test_a_model_without_the_modules_warms_nothing(
    glu_warmed, residual_warmed, gate_warmed, clip_warmed, output_gate_warmed, convolution_warmed, sink_warmed
):
    finalize_loaded_model(torch.nn.Linear(2, 2))
    for warmed in (
        glu_warmed,
        residual_warmed,
        gate_warmed,
        clip_warmed,
        output_gate_warmed,
        convolution_warmed,
        sink_warmed,
    ):
        assert warmed == []


def test_modules_on_cpu_or_a_host_without_cuda_warm_nothing(mini, monkeypatch):
    calls = []
    for name in (
        "warm_softcapped_glu_kernels",
        "warm_block_residual_kernels",
        "warm_message_gate_kernels",
        "warm_l2_clip_kernels",
        "warm_output_gate_kernels",
        "warm_short_convolution_kernels",
        "warm_dynamic_short_convolution_kernels",
        "warm_attention_sink_kernels",
    ):
        monkeypatch.setattr(inkling2_family, name, lambda *arguments: calls.append(arguments))
    finalize_loaded_model(mini)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(finalization, "apply_fla_launch_options", lambda: None)
    finalize_loaded_model(mini)
    assert calls == []


def test_the_glu_warmup_runs_the_chunked_and_the_contiguous_halves_forward_and_backward(monkeypatch):
    seen = []

    def eager(gate, up, gate_softcap, up_softcap):
        seen.append((gate.stride(0), up.stride(0), up.storage_offset()))
        return softcapped_glu.softcapped_silu_mul_eager(gate, up, gate_softcap, up_softcap)

    monkeypatch.setattr(softcapped_glu, "fused_softcapped_silu_mul", eager)
    softcapped_glu.warm_softcapped_glu_kernels(torch.device("cpu"), torch.bfloat16, EXPERT_WIDTH)
    assert seen == [(2 * EXPERT_WIDTH, 2 * EXPERT_WIDTH, EXPERT_WIDTH), (EXPERT_WIDTH, EXPERT_WIDTH, 0)]


def test_the_residual_warmup_runs_each_block_count_class_forward_and_backward(monkeypatch):
    seen = []

    def eager(blocks, partial, queries, eps):
        seen.append((blocks.shape[-2], blocks.dtype, partial.dtype, queries.shape[0]))
        out = block_residual.block_residual_eager(blocks, partial, queries, eps)
        out.register_hook(lambda grad: seen.append("backward"))
        return out

    monkeypatch.setattr(block_residual, "fused_block_residual", eager)
    block_residual.warm_block_residual_kernels(torch.device("cpu"), torch.bfloat16, torch.float32, 3, HIDDEN, 1e-6)
    expected = []
    for n_blocks in (0, 1, 2):
        expected += [(n_blocks, torch.bfloat16, torch.float32, 3), "backward"]
    assert seen == expected


def test_the_gate_warmup_runs_every_stack_slot_pairing_forward_and_backward(monkeypatch):
    seen = []

    def layout(t):
        return t.dtype, t.stride(0), t.storage_offset()

    def gate_input(hidden, message, eps, dtype):
        seen.append(("input", layout(hidden), layout(message), dtype))
        out = message_gate.gate_input_eager(hidden, message, eps, dtype)
        out.register_hook(lambda grad: seen.append("input backward"))
        return out

    def gate_mix(forget, gain, hidden, message):
        seen.append(("mix", layout(forget), layout(gain), layout(hidden), layout(message)))
        out = message_gate.gate_mix_eager(forget, gain, hidden, message)
        out.register_hook(lambda grad: seen.append("mix backward"))
        return out

    monkeypatch.setattr(message_gate, "fused_gate_input", gate_input)
    monkeypatch.setattr(message_gate, "fused_gate_mix", gate_mix)
    message_gate.warm_message_gate_kernels(
        torch.device("cpu"), HIDDEN, 1e-6, torch.bfloat16, torch.bfloat16, torch.float32, 3, 4
    )
    expected = []
    for hidden_slot in range(3):
        for message_slot in range(4):
            hidden = (torch.float32, 3 * HIDDEN, hidden_slot * HIDDEN)
            message = (torch.float32, 4 * HIDDEN, message_slot * HIDDEN)
            forget, gain = (torch.bfloat16, HIDDEN, 0), (torch.float32, HIDDEN, 0)
            expected += [("input", hidden, message, torch.bfloat16), ("mix", forget, gain, hidden, message)]
    assert [item for item in seen if isinstance(item, tuple)] == expected
    assert seen.count("input backward") == seen.count("mix backward") == 3 * 4


@pytest.mark.parametrize("scale_dtype", [None, torch.bfloat16, torch.float32], ids=["plain", "bf16", "fp32"])
def test_the_clip_warmup_runs_every_gradient_set_forward_and_backward(monkeypatch, scale_dtype):
    seen = []

    def eager(states, scale, threshold):
        scale_layout = None if scale is None else (scale.dtype, scale.requires_grad)
        seen.append((states.dtype, states.shape[1:], states.requires_grad, scale_layout))
        out = l2_clip.l2_clip_eager(states, scale, threshold)
        out.register_hook(lambda grad: seen.append("backward"))
        return out

    monkeypatch.setattr(l2_clip, "fused_l2_clip", eager)
    l2_clip.warm_l2_clip_kernels(torch.device("cpu"), torch.bfloat16, scale_dtype, 4, 32)
    if scale_dtype is None:
        grad_sets = [(True, None)]
    else:
        grad_sets = [(True, (scale_dtype, True)), (True, (scale_dtype, False)), (False, (scale_dtype, True))]
    expected = []
    for states_grad, scale_layout in grad_sets:
        expected += [(torch.bfloat16, (4, 32), states_grad, scale_layout), "backward"]
    assert seen == expected


def test_the_output_gate_warmup_runs_every_gradient_set_forward_and_backward(monkeypatch):
    seen = []

    def eager(attn_output, logits):
        seen.append(
            (attn_output.dtype, logits.dtype, logits.shape[1], attn_output.requires_grad, logits.requires_grad)
        )
        out = output_gate.output_gate_eager(attn_output, logits)
        out.register_hook(lambda grad: seen.append("backward"))
        return out

    monkeypatch.setattr(output_gate, "fused_output_gate", eager)
    output_gate.warm_output_gate_kernels(torch.device("cpu"), torch.bfloat16, torch.float32, 96)
    expected = []
    for grads in ((True, True), (True, False), (False, True)):
        expected += [(torch.bfloat16, torch.float32, 96, *grads), "backward"]
    assert seen == expected


def test_the_convolution_warmups_run_forward_and_backward_with_the_taps_trained_and_frozen(monkeypatch):
    seen = []

    def recording(name, eager):
        def fused(hidden, *arguments):
            taps = arguments[0] if name == "static" else arguments[1]
            seen.append((name, hidden.dtype, taps.dtype, taps.requires_grad))
            out = eager(hidden, *arguments)
            out.register_hook(lambda grad: seen.append(f"{name} backward"))
            return out

        return fused

    monkeypatch.setattr(
        short_convolution, "fused_short_convolution", recording("static", short_convolution.short_convolution_eager)
    )
    monkeypatch.setattr(
        short_convolution,
        "fused_dynamic_short_convolution",
        recording("dynamic", short_convolution.dynamic_short_convolution_eager),
    )
    short_convolution.warm_short_convolution_kernels(torch.device("cpu"), torch.float32, torch.bfloat16, 64, 4)
    short_convolution.warm_dynamic_short_convolution_kernels(
        torch.device("cpu"), torch.bfloat16, torch.float32, torch.bfloat16, 64, 2, 4
    )
    assert seen == [
        ("static", torch.float32, torch.bfloat16, True),
        "static backward",
        ("static", torch.float32, torch.bfloat16, False),
        "static backward",
        ("dynamic", torch.bfloat16, torch.float32, True),
        "dynamic backward",
        ("dynamic", torch.bfloat16, torch.float32, False),
        "dynamic backward",
    ]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
