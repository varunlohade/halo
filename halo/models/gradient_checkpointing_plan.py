"""The gradient-checkpointing plan: which text decoder layers a run checkpoints, chosen from one fully checkpointed
step. Policies replay the same forward, so losses and gradients match full checkpointing on deterministic kernels.

A model that loops some of its layers (Inkling-2-Mini) runs a looped layer once per pass, so an unchecked looped layer
holds one activation set per pass. Its plan prices each layer by its passes and adds layers to the checkpointed set one
at a time (:func:`looped_candidate_policies`), where an unlooped model picks an ``every_n_layers``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model

RUN_PLAN_VERSION = 2
CHECKPOINTING_OFF = 0
# A looped model's record: its policy is the explicit ``checkpointed_layers``, not an every_n_layers rule.
PER_LAYER_POLICY = -1
# Device share a prediction may fill. Dropless EP routing moves the hot rank's receive count from step to
# step, so an EP group plans with more headroom than its measured step showed.
DENSE_BUDGET_FRACTION = 0.85
EP_BUDGET_FRACTION = 0.75
PLAN_OFF_REMEDY = (
    "Set gradient_checkpointing_plan: off (with gradient_checkpointing_kwargs.every_n_layers for a fixed policy; a "
    "looped model plans by default until every_n_layers is set)"
)
# A looped model's floor rises this many per-layer candidates per unfinished run: three unlooped layers, or three
# looped ones (nine calls), so a relaunch after an OOM frees more than one layer call.
LOOPED_FLOOR_STEP = 3


@dataclass(frozen=True)
class StepMemory:
    """Bytes. ``head_phase_peak`` is the peak before the first backward recompute, ``backward_peak`` before the
    optimizer step; ``layer_recompute_bytes`` is what one layer's recompute leaves allocated (its uncheckpointed saved
    set) and ``non_torch_bytes`` the memory outside the allocator (CUDA context, DeepEP and NCCL buffers)."""

    peak: int
    head_phase_peak: int
    backward_peak: int
    layer_recompute_bytes: int
    layer_input_bytes: int
    reserved_peak: int
    non_torch_bytes: int


@dataclass(frozen=True)
class PlanContext:
    """The rank-uniform facts the refusal rules read, and the fingerprint a recorded plan is valid for."""

    num_layers: int
    gradient_checkpointing: bool
    every_n_layers_configured: bool
    offload: bool
    pp_size: int
    torch_compile: bool
    trains_on_generated_rollouts: bool
    auto_find_batch_size: bool
    packed_rows: bool
    multimodal_rows: bool
    ep_group_size: int
    # Each text decoder layer's calls per forward (``layer_passes``), empty for a model that loops nothing.
    layer_passes: tuple[int, ...] = ()
    fingerprint: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GradientCheckpointingPlan:
    """``every_n_layers`` is :data:`PER_LAYER_POLICY` on a looped model, whose ``checkpointed_layers`` name the
    layers."""

    every_n_layers: int
    fingerprint: dict[str, Any]
    finished: bool = False
    version: int = RUN_PLAN_VERSION
    checkpointed_layers: tuple[int, ...] | None = None


def refusal_reasons(ctx: PlanContext) -> list[str]:
    reasons = []
    if not ctx.gradient_checkpointing:
        reasons.append("gradient_checkpointing is off: there is no recompute to relax")
    if ctx.layer_passes and len(ctx.layer_passes) != ctx.num_layers:
        reasons.append(
            f"the config gives passes for {len(ctx.layer_passes)} layers but the text decoder holds "
            f"{ctx.num_layers}, so the passes cannot be matched to the layers"
        )
    if ctx.num_layers == 0:
        reasons.append(
            "the text decoder layers are not GradientCheckpointingLayer (the model checkpoints at the model level), "
            "so no per-layer policy applies"
        )
    if ctx.every_n_layers_configured:
        reasons.append("gradient_checkpointing_kwargs sets every_n_layers: an explicit policy is never overridden")
    if ctx.offload:
        reasons.append("activation offload holds the checkpoints on the host, so device readings do not price them")
    if ctx.pp_size > 1:
        reasons.append(
            "pipeline parallelism: a stage holds one activation set per in-flight microbatch, so one step's "
            "reading prices no schedule position, and the stage builder owns its checkpointing"
        )
    if ctx.torch_compile:
        reasons.append("torch_compile: flipping a layer's checkpointing retraces its graph on every rank")
    if ctx.trains_on_generated_rollouts:
        reasons.append(
            "the trainer re-enables checkpointing around each generation (TRL), which resets every layer's flag"
        )
    if ctx.auto_find_batch_size:
        reasons.append(
            "auto_find_batch_size answers an OOM by halving the batch mid-run, under a plan measured for the full one"
        )
    if not ctx.packed_rows:
        reasons.append(
            "the collator does not pack the rows and they do not all fill max_length, so micro-batches vary in token "
            "count and the measured step need not be the largest (SFT packs them under packing: true or from a "
            "corpus pre-processed packed, and takes a corpus whose every row holds exactly max_length tokens)"
        )
    if ctx.multimodal_rows:
        reasons.append("multimodal rows: vision activations do not scale with the measured text shape")
    return reasons


def reject_unplannable_run(ctx: PlanContext) -> None:
    reasons = refusal_reasons(ctx)
    if reasons:
        raise ValueError(
            f"gradient_checkpointing_plan: auto is refused for this run: {'; '.join(reasons)}. {PLAN_OFF_REMEDY}, "
            "or change what a reason names."
        )


def checkpointed_layer_count(num_layers: int, every_n_layers: int) -> int:
    """Under transformers' ``index % k == 0`` rule; 0 for off."""
    if every_n_layers == CHECKPOINTING_OFF:
        return 0
    return -(-num_layers // every_n_layers)


def predict_peak(step: StepMemory, num_layers: int, every_n_layers: int) -> int:
    """A layer that stops being checkpointed holds ``layer_recompute_bytes - layer_input_bytes`` more through the
    forward and the backward, and with no layer checkpointed the backward loses its recompute; the optimizer phase,
    after the activations are freed, is the same under every policy."""
    checkpointed = checkpointed_layer_count(num_layers, every_n_layers)
    extra = (num_layers - checkpointed) * (step.layer_recompute_bytes - step.layer_input_bytes)
    head_phase = step.head_phase_peak + extra
    backward = step.backward_peak + extra - (step.layer_recompute_bytes if checkpointed == 0 else 0)
    return max(head_phase, backward, step.peak)


def candidate_policies(num_layers: int) -> list[int]:
    """From least to most recompute. Every step checkpoints more layers than the last, so a restart whose floor rises
    one step (:func:`recompute_floor_index`) always moves activations into recompute."""
    policies, checkpointed = [CHECKPOINTING_OFF], 0
    for k in (8, 4, 3, 2):
        count = checkpointed_layer_count(num_layers, k)
        if k <= num_layers and count > checkpointed:
            policies.append(k)
            checkpointed = count
    return [*policies, 1]


def plan_budget_bytes(step: StepMemory, total_device_bytes: int, ep_group_size: int) -> int:
    """The budget fraction net of the memory outside the allocator, scaled by the measured allocated-to-reserved ratio,
    since the device holds what the allocator reserves, fragmentation included."""
    fraction = EP_BUDGET_FRACTION if ep_group_size > 1 else DENSE_BUDGET_FRACTION
    device_share = int(total_device_bytes * fraction) - step.non_torch_bytes
    return device_share * step.peak // max(step.reserved_peak, step.peak)


def resolve_policy(step: StepMemory, num_layers: int, budget_bytes: int, floor_index: int = 0) -> tuple[int, int]:
    """The least-recompute policy from ``floor_index`` on whose predicted peak fits, with that prediction."""
    for k in candidate_policies(num_layers)[floor_index:]:
        predicted = predict_peak(step, num_layers, k)
        if predicted <= budget_bytes or k == 1:
            return k, predicted
    raise AssertionError("unreachable: full checkpointing is always a candidate")


def is_looped_plan(layer_passes: tuple[int, ...]) -> bool:
    return any(passes > 1 for passes in layer_passes)


def looped_candidate_policies(layer_passes: tuple[int, ...]) -> list[tuple[int, ...]]:
    """Checkpointed layer sets from least to most recompute, each one layer more than the last: none, then the unlooped
    layers, then the looped ones, each group in layer order. Every layer call frees about the same activations as it
    costs in recompute, so the order only sets the step size: one call per unlooped layer, then one per pass."""
    order = [i for i, p in enumerate(layer_passes) if p == 1] + [i for i, p in enumerate(layer_passes) if p > 1]
    return [tuple(sorted(order[:count])) for count in range(len(order) + 1)]


def predict_looped_peak(step: StepMemory, layer_passes: tuple[int, ...], checkpointed: tuple[int, ...]) -> int:
    """:func:`predict_peak` with each unchecked layer holding its extra activations once per pass: every pass of a
    checkpointed looped layer is its own checkpoint frame, so ``layer_recompute_bytes`` (the largest frame's) prices
    one call."""
    held = step.layer_recompute_bytes - step.layer_input_bytes
    kept = set(checkpointed)
    extra = sum(passes * held for index, passes in enumerate(layer_passes) if index not in kept)
    head_phase = step.head_phase_peak + extra
    backward = step.backward_peak + extra - (step.layer_recompute_bytes if not kept else 0)
    return max(head_phase, backward, step.peak)


def resolve_looped_policy(
    step: StepMemory, layer_passes: tuple[int, ...], budget_bytes: int, floor_index: int = 0
) -> tuple[tuple[int, ...], int]:
    """The least-recompute layer set from ``floor_index`` on whose predicted peak fits, with that prediction."""
    candidates = looped_candidate_policies(layer_passes)
    for checkpointed in candidates[floor_index:]:
        predicted = predict_looped_peak(step, layer_passes, checkpointed)
        if predicted <= budget_bytes or len(checkpointed) == len(layer_passes):
            return checkpointed, predicted
    raise AssertionError("unreachable: full checkpointing is always a candidate")


def fingerprint_mismatches(saved: dict[str, Any], live: dict[str, Any]) -> list[str]:
    return [
        f"{key}: saved={saved.get(key, '<absent>')!r} live={live.get(key, '<absent>')!r}"
        for key in sorted(set(saved) | set(live))
        if saved.get(key) != live.get(key)
    ]


def recompute_floor_index(
    record: GradientCheckpointingPlan | None,
    fingerprint: dict[str, Any],
    num_layers: int,
    layer_passes: tuple[int, ...] = (),
) -> int:
    """One step more recompute than a plan the previous run ended before finishing on (an OOM, a crash or a
    preemption), so a plan never replays into the same OOM. 0 without a record for these inputs or a finished run."""
    if record is None or record.finished or fingerprint_mismatches(record.fingerprint, fingerprint):
        return 0
    if is_looped_plan(layer_passes):
        looped = looped_candidate_policies(layer_passes)
        named = tuple(record.checkpointed_layers or ())
        if record.every_n_layers != PER_LAYER_POLICY or named not in looped:
            raise ValueError(
                f"The checkpointing plan record names every_n_layers={record.every_n_layers}, checkpointed_layers="
                f"{record.checkpointed_layers}, not one of the per-layer policies the plan chooses from for this "
                "looped model."
            )
        return min(looped.index(named) + LOOPED_FLOOR_STEP, len(looped) - 1)
    policies = candidate_policies(num_layers)
    if record.every_n_layers not in policies:
        raise ValueError(
            f"The checkpointing plan record names every_n_layers={record.every_n_layers}, not one of the policies "
            f"{policies} the plan chooses from for {num_layers} layers."
        )
    return min(policies.index(record.every_n_layers) + 1, len(policies) - 1)


def plan_layers(model: torch.nn.Module) -> list[GradientCheckpointingLayer]:
    """The text decoder list, or none when its layers are not all ``GradientCheckpointingLayer``. A multimodal
    checkpoint's vision blocks keep their flags, as a text run never calls them."""
    backbone = backbone_with_layers(base_transformers_model(model))
    layers = list(decoder_layers(backbone)) if backbone is not None else []
    return layers if all(isinstance(layer, GradientCheckpointingLayer) for layer in layers) else []


def apply_checkpointing_policy(model: torch.nn.Module, every_n_layers: int) -> int:
    """Only the flags move, as ``gradient_checkpointing_disable``/``enable`` would replace the installed scoped
    checkpoint function. Returns the count checkpointed."""
    count = len(plan_layers(model))
    if every_n_layers == CHECKPOINTING_OFF:
        return apply_checkpointed_layers(model, ())
    return apply_checkpointed_layers(model, tuple(range(0, count, every_n_layers)))


def apply_checkpointed_layers(model: torch.nn.Module, checkpointed: tuple[int, ...]) -> int:
    """:func:`apply_checkpointing_policy` for an explicit set of layer indices. Returns the count checkpointed."""
    layers = plan_layers(model)
    if not layers:
        raise RuntimeError(
            f"{type(model).__name__} has no text decoder GradientCheckpointingLayer to set a policy on."
        )
    kept = set(checkpointed)
    for index, layer in enumerate(layers):
        layer.gradient_checkpointing = index in kept
    return sum(layer.gradient_checkpointing for layer in layers)
