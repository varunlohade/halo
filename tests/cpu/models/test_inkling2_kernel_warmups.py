#!/usr/bin/env python
"""Load-time kernel warm-ups of Inkling 2: the family patch registers them, ``finalize_loaded_model`` runs them over
the loaded model, and each warms the layouts read off that model's modules, skipping the knob off, a non-CUDA module
and a model without the modules; each kernel warm-up runs every operand layout and block count a step selects, forward
and backward. The kernels themselves run in ``tests/gpu/kernels``."""

import pytest
import torch

from halo.kernels import block_residual, l2_clip, message_gate, softcapped_glu
from halo.model_loading import finalization
from halo.model_loading.finalization import finalize_loaded_model
from halo.models import kernel_warmups
from halo.models.families import inkling2 as inkling2_family
from tests.common.inkling2 import TINY_INKLING2_TEXT
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

CUDA = torch.device("cuda", 0)
HIDDEN = TINY_INKLING2_TEXT["hidden_size"]
EXPERT_WIDTH = TINY_INKLING2_TEXT["moe_intermediate_size"]
# Sliding layers read one query, full-attention layers three, Mini's message read four.
QUERY_COUNTS = (1, 3, 4)
GATE_RANK = 8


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


def test_the_family_patch_registers_each_warmup_once():
    inkling2_family.apply_inkling2_patches()
    assert kernel_warmups._warmups == [
        inkling2_family.warm_softcapped_glu,
        inkling2_family.warm_attention_residuals,
        inkling2_family.warm_message_gates,
        inkling2_family.warm_l2_clips,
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
        (torch.bfloat16, scale_dtype, trains, heads, width)
        for module in mini.modules()
        if hasattr(module, "linear") and hasattr(module, "norm")
        for scale_dtype, trains, heads, width in [
            (module.norm.scale.dtype, True, *module.norm.scale.shape)
            if hasattr(module.norm, "scale")
            else (None, False, module.linear.weight.shape[0] // module.head_dim, module.head_dim)
        ]
        if "L2Clip" in type(module.norm).__name__
    }
    assert {(None, False, config.num_key_value_heads, config.head_dim)} <= {call[2:] for call in clip_warmed}
    assert (torch.bfloat16, True, config.num_attention_heads, config.d_rel) in {call[2:] for call in clip_warmed}
    assert sorted(clip_warmed, key=str) == sorted(((CUDA, *clip) for clip in clips), key=str)


def test_a_frozen_clip_scale_warms_the_backward_without_its_gradient(clip_warmed, mini):
    for module in mini.modules():
        if "ScaledL2Clip" in type(module).__name__:
            module.scale.requires_grad_(False)
    finalize_loaded_model(mini)
    assert {call[3] for call in clip_warmed} == {False}


@pytest.mark.parametrize(
    "switch",
    [
        "fused_softcapped_glu_enabled",
        "fused_block_residual_enabled",
        "fused_message_gate_enabled",
        "fused_l2_clip_enabled",
    ],
    ids=["glu", "residual", "gate", "clip"],
)
def test_a_knob_off_warms_nothing_of_its_kernel(
    glu_warmed, residual_warmed, gate_warmed, clip_warmed, mini, monkeypatch, switch
):
    monkeypatch.setattr(inkling2_family, switch, lambda: False)
    finalize_loaded_model(mini)
    assert (glu_warmed == []) == (switch == "fused_softcapped_glu_enabled")
    assert (residual_warmed == []) == (switch == "fused_block_residual_enabled")
    assert (gate_warmed == []) == (switch == "fused_message_gate_enabled")
    assert (clip_warmed == []) == (switch == "fused_l2_clip_enabled")


def test_a_model_without_the_modules_warms_nothing(glu_warmed, residual_warmed, gate_warmed, clip_warmed):
    finalize_loaded_model(torch.nn.Linear(2, 2))
    assert glu_warmed == residual_warmed == gate_warmed == clip_warmed == []


def test_modules_on_cpu_or_a_host_without_cuda_warm_nothing(mini, monkeypatch):
    calls = []
    for name in (
        "warm_softcapped_glu_kernels",
        "warm_block_residual_kernels",
        "warm_message_gate_kernels",
        "warm_l2_clip_kernels",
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


@pytest.mark.parametrize(
    "scale_dtype, trains",
    [(None, False), (torch.bfloat16, True), (torch.float32, False)],
    ids=["plain", "trains", "frozen"],
)
def test_the_clip_warmup_runs_forward_and_backward(monkeypatch, scale_dtype, trains):
    seen = []

    def eager(states, scale, threshold):
        seen.append((states.dtype, states.shape[1:], None if scale is None else (scale.dtype, scale.requires_grad)))
        out = l2_clip.l2_clip_eager(states, scale, threshold)
        out.register_hook(lambda grad: seen.append("backward"))
        return out

    monkeypatch.setattr(l2_clip, "fused_l2_clip", eager)
    l2_clip.warm_l2_clip_kernels(torch.device("cpu"), torch.bfloat16, scale_dtype, trains, 4, 32)
    scale = None if scale_dtype is None else (scale_dtype, trains)
    assert seen == [(torch.bfloat16, (4, 32), scale), "backward"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
