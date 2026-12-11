"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, the compact relative logits ``inkling2_relative_flex`` reads, short convolutions whose taps
stop at the start of each packed document, the block and message attention residuals as plain matmuls, and on CUDA
the attention residuals, the softcapped SwiGLU, Mini's message gate, the attention output gate, the attention L2 clips,
the short convolutions and the attention sinks on Triton kernel pairs."""

from __future__ import annotations

import functools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels.attention_sink import (
    fused_attention_sink,
    fused_attention_sink_enabled,
    warm_attention_sink_kernels,
)
from halo.kernels.block_residual import (
    fused_block_residual,
    fused_block_residual_enabled,
    warm_block_residual_kernels,
)
from halo.kernels.l2_clip import fused_l2_clip, fused_l2_clip_enabled, warm_l2_clip_kernels
from halo.kernels.message_gate import (
    fused_gate_input,
    fused_gate_mix,
    fused_message_gate_enabled,
    warm_message_gate_kernels,
)
from halo.kernels.output_gate import fused_output_gate, fused_output_gate_enabled, warm_output_gate_kernels
from halo.kernels.short_convolution import (
    fused_dynamic_short_convolution,
    fused_short_convolution,
    fused_short_convolution_enabled,
    warm_dynamic_short_convolution_kernels,
    warm_short_convolution_kernels,
)
from halo.kernels.softcapped_glu import (
    fused_softcapped_glu_enabled,
    fused_softcapped_silu_mul,
    warm_softcapped_glu_kernels,
)
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    attention_sink_eager,
    attention_sink_layouts,
    install_cuda_sink_forward,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.segment_markers import positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward
UPSTREAM_MESSAGE_GATE_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageGate.forward
UPSTREAM_SOFTCAPPED_SWIGLU_FORWARD = inkling2_modeling.Inkling2SoftcappedSwiGLU.forward
# Per ``(class prefix, clip)``, as ``("Inkling2Loop", "ScaledL2Clip")``.
UPSTREAM_L2_CLIP_FORWARDS = {
    (prefix, clip): getattr(modeling, prefix + clip).forward
    for modeling, prefix in ((inkling2_modeling, "Inkling2"), (inkling2_loop_modeling, "Inkling2Loop"))
    for clip in ("L2Clip", "ScaledL2Clip", "LogScaledL2Clip")
}
UPSTREAM_GATED_OUTPUT_PROJECTION_FORWARD = inkling2_modeling.Inkling2GatedOutputProjection.forward
UPSTREAM_SHORT_CONVOLUTION_FORWARD = inkling2_modeling.Inkling2ShortConvolution.forward
UPSTREAM_DYNAMIC_SHORT_CONVOLUTION_FORWARD = inkling2_modeling.Inkling2DynamicShortConvolution.forward

_SOFTCAPPED_SWIGLU_CLASSES = (
    inkling2_modeling.Inkling2SoftcappedSwiGLU,
    inkling2_loop_modeling.Inkling2LoopSoftcappedSwiGLU,
)
_L2_CLIP_CLASSES = (inkling2_modeling.Inkling2L2Clip, inkling2_loop_modeling.Inkling2LoopL2Clip)
_SCALED_L2_CLIP_CLASSES = (
    inkling2_modeling.Inkling2ScaledL2Clip,
    inkling2_modeling.Inkling2LogScaledL2Clip,
    inkling2_loop_modeling.Inkling2LoopScaledL2Clip,
    inkling2_loop_modeling.Inkling2LoopLogScaledL2Clip,
)
_GATED_OUTPUT_PROJECTION_CLASSES = (
    inkling2_modeling.Inkling2GatedOutputProjection,
    inkling2_loop_modeling.Inkling2LoopGatedOutputProjection,
)
_ATTENTION_RESIDUAL_CLASSES = (
    inkling2_modeling.Inkling2BlockAttentionResidual,
    inkling2_loop_modeling.Inkling2LoopBlockAttentionResidual,
    inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual,
)
_SHORT_CONVOLUTION_CLASSES = (
    inkling2_modeling.Inkling2ShortConvolution,
    inkling2_loop_modeling.Inkling2LoopShortConvolution,
)
_DYNAMIC_SHORT_CONVOLUTION_CLASSES = (
    inkling2_modeling.Inkling2DynamicShortConvolution,
    inkling2_loop_modeling.Inkling2LoopDynamicShortConvolution,
)

# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start, and
# whether a row restarts.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_RESTARTS_ATTR = "_inkling2_restarts"


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


def _unweighted_norm_epsilon(norm: nn.Module) -> float:
    """The epsilon of Inkling's weightless norm, whichever spelling the transformers release gives it."""
    eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", None))
    if eps is None:
        raise AttributeError(f"{type(norm).__name__} exposes neither `variance_epsilon` nor `eps`")
    return eps


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its block states, as two matmuls and a softmax over the blocks. Under SDPA the
    memory-efficient kernel's backward holds a gradient tile of a whole query block per position, three times this peak
    at Inkling-2-Small's width; upstream's attention interface runs the eager attention for this family, the same two
    matmuls. On CUDA the kernel pair runs the same maths without the stacked fp32 copies."""
    if partial_block_states.is_cuda and fused_block_residual_enabled():
        queries = self.query.float().view(-1, partial_block_states.shape[-1])
        return fused_block_residual(
            block_states, partial_block_states, queries, _unweighted_norm_epsilon(self.norm)
        ).unbind(-2)
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = self.query.float().view(-1, hidden_size)
    # [..., blocks, queries], normalized over the blocks
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return (weights.transpose(-1, -2) @ stacked_states).unbind(-2)


def _softcapped_swiglu_forward(upstream):
    """``act_fn(gate, up)`` on the fused kernel pair on CUDA, else upstream's eight fp32 ops."""

    @functools.wraps(upstream)
    def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if gate.is_cuda and fused_softcapped_glu_enabled():
            return fused_softcapped_silu_mul(gate, up, self.gate_softcap.softcap, self.up_softcap.softcap)
        return upstream(self, gate, up)

    return forward


def _takes_fused_l2_clip(hidden_states: torch.Tensor) -> bool:
    """CUDA states with the knob on. Under autocast the clips run upstream's ops: the kernel's maths would match (upstream
    clips in fp32 either way), but the states would arrive at autocast's dtype, not the linear's the load-time warm-up
    compiles for, and the step would compile."""
    return (
        hidden_states.is_cuda and fused_l2_clip_enabled() and not torch.is_autocast_enabled(hidden_states.device.type)
    )


def _l2_clip_forward(upstream):
    """The keys' ``L2Clip`` on the fused kernel pair, else upstream's ops."""

    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if _takes_fused_l2_clip(hidden_states):
            return fused_l2_clip(hidden_states, None, self.threshold)
        return upstream(self, hidden_states)

    return forward


def _scaled_l2_clip_forward(upstream):
    """The queries' and relative states' ``ScaledL2Clip`` on the fused kernel pair, its scale read in place, else
    upstream's ops."""

    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        if _takes_fused_l2_clip(hidden_states):
            return fused_l2_clip(hidden_states, self.scale, self.threshold)
        return upstream(self, hidden_states, position_ids)

    return forward


def _log_scaled_l2_clip_forward(upstream):
    """Full attention's ``LogScaledL2Clip``: the scaled clip on the fused kernel pair, then upstream's ``log_scale``.
    Upstream clips at fp32 and casts to the input dtype after; the kernel's one cast at the end is that rounding."""

    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        if _takes_fused_l2_clip(hidden_states):
            clipped = fused_l2_clip(hidden_states, self.scale, self.l2_clip.threshold)
            return self.log_scale(clipped, position_ids)
        return upstream(self, hidden_states, position_ids)

    return forward


def _takes_fused_output_gate(attn_output: torch.Tensor) -> bool:
    """As :func:`_takes_fused_l2_clip`, for the same reason: autocast's dtype is not one the warm-up compiles for."""
    return (
        attn_output.is_cuda and fused_output_gate_enabled() and not torch.is_autocast_enabled(attn_output.device.type)
    )


def _gated_output_projection_forward(upstream):
    """``linear(attn_output * sigmoid(gate_proj(hidden_states)))``, the gating between the two linears on the fused
    kernel pair, else upstream's ops."""

    @functools.wraps(upstream)
    def forward(self, attn_output: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        if _takes_fused_output_gate(attn_output):
            return self.linear(fused_output_gate(attn_output, self.gate_proj(hidden_states)))
        return upstream(self, attn_output, hidden_states)

    return forward


def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """``linear`` through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on input at its weight's
    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32
    input would not meet."""
    return linear(inputs.to(linear.weight.dtype)).float()


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``. Upstream runs the two gate projections on fp32
    inputs against the weights it pins to fp32, which the run dtype casts. On CUDA one kernel pair builds the down
    projection's input and one mixes; projections that share the down projection's dtype read its output as it is, the
    fp32 round trip between them changing no value. Under autocast it runs upstream's forward as is, by choice: autocast
    hands upstream's tanh the projections' outputs at its dtype, which both paths here would upcast first."""
    if torch.is_autocast_enabled(hidden_states.device.type):
        return UPSTREAM_MESSAGE_GATE_FORWARD(self, hidden_states, message)
    hidden_states, message = hidden_states.float(), message.float()
    if hidden_states.is_cuda and fused_message_gate_enabled():
        gate_hidden_states = self.down_proj(
            fused_gate_input(hidden_states, message, _unweighted_norm_epsilon(self.norm), self.down_proj.weight.dtype)
        )
        projections = (self.forget_gate_proj, self.message_gate_proj)
        if any(projection.weight.dtype != gate_hidden_states.dtype for projection in projections):
            gate_hidden_states = gate_hidden_states.float()
        forget_gate, message_gate = (
            projection(gate_hidden_states.to(projection.weight.dtype)) for projection in projections
        )
        return fused_gate_mix(forget_gate, message_gate, hidden_states, message)
    gate_hidden_states = torch.cat([self.norm(hidden_states), self.norm(message)], dim=-1)
    gate_hidden_states = self.down_proj(gate_hidden_states.to(self.down_proj.weight.dtype)).float()
    forget_gate = torch.tanh(_gate_projection(self.forget_gate_proj, gate_hidden_states))
    message_gate = torch.tanh(_gate_projection(self.message_gate_proj, gate_hidden_states))
    return (1 - forget_gate) * hidden_states + message_gate * message


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: a looped layer's four queries (query, key, value, MLP) attend over the previous
    pass's block states, as :func:`_block_attention_residual_forward`. Upstream hands them to the attention interface,
    which under ``inkling2_relative_flex`` would run the toolkit kernel on a call that has no heads."""
    if partial_block_states.is_cuda and fused_block_residual_enabled():
        queries = self.query[loop_layer_idx].float()
        return fused_block_residual(block_states, partial_block_states, queries, _unweighted_norm_epsilon(self.norm))
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = self.query[loop_layer_idx].float()
    # [..., blocks, 4], normalized over the blocks -> [..., 4, hidden]
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked_states


def _takes_fused_sink(attended: torch.Tensor) -> bool:
    """A bf16 output with the knob on. Under autocast the sinks arrive at autocast's dtype, not ``sink_proj``'s the
    load-time warm-up compiles for, and the step would compile."""
    return (
        attended.dtype == torch.bfloat16
        and fused_attention_sink_enabled()
        and not torch.is_autocast_enabled(attended.device.type)
    )


def _cuda_sink_forward(attended: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor) -> torch.Tensor:
    """``inkling2_relative_flex``'s sinks on CUDA: the fused kernel pair on a bf16 output, else the eager ops."""
    sink = fused_attention_sink if _takes_fused_sink(attended) else attention_sink_eager
    return sink(attended, lse, sinks)


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, the ``[batch, heads, q_len, rel_extent]`` logits in place of the dense
    ``[batch, heads, q_len, kv_len]`` bias the eager path adds."""

    def forward(self, hidden_states, relative_distance, position_ids):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = self.norm(relative_states, position_ids)
        # relative_states: [batch, q_len, num_heads, d_rel] -> [batch, num_heads, q_len, rel_extent]
        # Transposed before the matmul, so the logits are born contiguous and their gradient needs no full-size copy.
        return relative_states.transpose(1, 2) @ self.proj

    return forward


def _decoder_layer_forward(upstream):
    """Sets what the layer's patched modules read for this call: whether the relative logits stay compact, and on each
    short convolution the ``position_ids`` of a full-sequence forward (None under a KV cache). Set per layer call, so
    a gradient-checkpoint recompute, which calls the layer again, sets it too, as does each pass of a looped layer."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        attention = self.self_attn
        attention.relative_position_bias.emits_compact_logits = (
            attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        )
        positions = kwargs.get("position_ids") if kwargs.get("cache") is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        try:
            return upstream(self, *args, **kwargs)
        finally:
            for convolution in convolutions:
                convolution.document_positions = None

    return forward


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    cache = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _CROSSING_TAPS_ATTR, cache)
    if kernel_size not in cache:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def _has_restart(position_ids: torch.Tensor) -> bool:
    restarts = getattr(position_ids, _RESTARTS_ATTR, None)
    if restarts is None:
        restarts = positions_restart(position_ids)
        setattr(position_ids, _RESTARTS_ATTR, restarts)
    return restarts


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return ()
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps


def _runs_fused(hidden_states, cache, kwargs) -> bool:
    """Whether a full-sequence forward runs its kernel pair: CUDA, knob on, no autocast. Otherwise it runs the eager
    path below, upstream's forward or, on a packed row, the eager correction."""
    fused = (
        cache is None
        and hidden_states.is_cuda
        and fused_short_convolution_enabled()
        and not torch.is_autocast_enabled(hidden_states.device.type)
    )
    if fused and kwargs.get("seq_idx") is not None:
        raise ValueError(
            "the fused short convolutions stop their taps at document starts from position_ids, not seq_idx: Halo "
            "never sets seq_idx for Inkling 2, whose packed documents run as one [1, N] row."
        )
    return fused


def _short_convolution_forward(upstream):
    """On a packed row, the upstream convolution less the taps that reach into the previous document; a row holding
    one document runs the upstream forward. On CUDA one kernel pair runs either, casts, mask, residual and scale
    included."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if _runs_fused(hidden_states, cache, kwargs):
            if self.conv1d.bias is not None:
                raise ValueError("the fused short convolution takes no bias; upstream builds its conv1d without one")
            positions = self.document_positions if taps else None
            return fused_short_convolution(hidden_states, self.conv1d.weight, conv_mask, positions)
        if hidden_states.is_cuda and hidden_states.data_ptr() % 16:
            # causal_conv1d's channel-last kernel reads 16-byte vectors from the first state; fp32 states reach it
            # uncopied, so a view off that alignment faults with a misaligned address.
            hidden_states = hidden_states.clone(memory_format=torch.contiguous_format)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias)
        # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _dynamic_short_convolution_forward(upstream):
    """On a packed row, the upstream convolution with each tap's weight zeroed where it reaches into the previous
    document; a row holding one document runs the upstream forward. On CUDA one kernel pair runs either around the
    module's own ``weight_proj`` call."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if _runs_fused(hidden_states, cache, kwargs):
            positions = self.document_positions if taps else None
            dynamic_weights = self.weight_proj(dynamic_input)
            return fused_dynamic_short_convolution(
                hidden_states, dynamic_weights, self.static_weight, self.num_heads, conv_mask, positions
            )
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
        positions = self.document_positions[0]
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        weights = weights * reach[None, :, None, None, :]

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
    }
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    verify_upstream_parameters(cls("SoftcappedSwiGLU").forward, ("self", "gate", "up"), "_softcapped_swiglu_forward")
    verify_upstream_parameters(cls("L2Clip").forward, ("self", "hidden_states"), "_l2_clip_forward")
    verify_upstream_parameters(
        cls("ScaledL2Clip").forward, ("self", "hidden_states", "position_ids"), "_scaled_l2_clip_forward"
    )
    verify_upstream_parameters(
        cls("LogScaledL2Clip").forward, ("self", "hidden_states", "position_ids"), "_log_scaled_l2_clip_forward"
    )
    verify_upstream_parameters(
        cls("GatedOutputProjection").forward,
        ("self", "attn_output", "hidden_states"),
        "_gated_output_projection_forward",
    )
    patch_layer_forward(router, _router_forward)
    patch_layer_forward(cls("SoftcappedSwiGLU"), _softcapped_swiglu_forward(cls("SoftcappedSwiGLU").forward))
    patch_layer_forward(cls("L2Clip"), _l2_clip_forward(cls("L2Clip").forward))
    patch_layer_forward(cls("ScaledL2Clip"), _scaled_l2_clip_forward(cls("ScaledL2Clip").forward))
    patch_layer_forward(cls("LogScaledL2Clip"), _log_scaled_l2_clip_forward(cls("LogScaledL2Clip").forward))
    patch_layer_forward(
        cls("GatedOutputProjection"), _gated_output_projection_forward(cls("GatedOutputProjection").forward)
    )
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    patch_layer_forward(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    for name in decoder_layers:
        layer = cls(name)
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward))


def softcapped_glu_layouts(model: nn.Module) -> set[tuple[torch.device, torch.dtype, int]]:
    """``(device, dtype, width)`` of each upstream expert bank of ``model``, its ``act_fn`` the softcapped SwiGLU."""
    return {
        (module.gate_up_proj.device, module.gate_up_proj.dtype, module.intermediate_dim)
        for module in model.modules()
        if isinstance(getattr(module, "act_fn", None), _SOFTCAPPED_SWIGLU_CLASSES)
        and isinstance(getattr(module, "gate_up_proj", None), torch.Tensor)
    }


def warm_softcapped_glu(model: nn.Module) -> None:
    """Compile the softcapped SwiGLU kernel pair each CUDA expert bank of ``model`` runs, in its weights' dtype, so no
    step compiles one. Rank-local, no collective; a no-op with the knob off. An EP layer warms its own activation."""
    if not fused_softcapped_glu_enabled() or not torch.cuda.is_available():
        return
    for device, dtype, width in sorted(softcapped_glu_layouts(model), key=str):
        if device.type == "cuda":
            warm_softcapped_glu_kernels(device, dtype, width)


def _residual_query_count(residual: nn.Module) -> int:
    return 1 if residual.query.dim() == 1 else residual.query.shape[-2]


def attention_residual_layouts(model: nn.Module) -> set[tuple[torch.device, int, int, float]]:
    """``(device, query count, hidden size, norm eps)`` of each block and message attention residual of ``model``."""
    return {
        (
            module.query.device,
            _residual_query_count(module),
            module.query.shape[-1],
            _unweighted_norm_epsilon(module.norm),
        )
        for module in model.modules()
        if isinstance(module, _ATTENTION_RESIDUAL_CLASSES)
    }


def warm_attention_residuals(model: nn.Module) -> None:
    """Compile the attention residual kernel pair each CUDA residual of ``model`` runs, so no step compiles one: its
    blocks at the input embeddings' dtype, which the decoder's states carry, and its partial state at that dtype and
    at fp32, as the MLP input upcasts it. Rank-local, no collective; a no-op with the knob off or no input embeddings."""
    if not fused_block_residual_enabled() or not torch.cuda.is_available():
        return
    layouts = [layout for layout in attention_residual_layouts(model) if layout[0].type == "cuda"]
    get_input_embeddings = getattr(model, "get_input_embeddings", None)
    if not layouts or get_input_embeddings is None:
        return
    dtype = get_input_embeddings().weight.dtype
    for device, n_queries, hidden, eps in sorted(layouts, key=str):
        for partial_dtype in dict.fromkeys((dtype, torch.float32)):
            warm_block_residual_kernels(device, dtype, partial_dtype, n_queries, hidden, eps)


def message_gate_layouts(
    model: nn.Module,
) -> set[tuple[torch.device, int, float, torch.dtype, torch.dtype, torch.dtype]]:
    """``(device, hidden size, norm eps, down, forget and message gate projection dtypes)`` of each message gate of
    ``model``."""
    return {
        (
            module.down_proj.weight.device,
            module.forget_gate_proj.weight.shape[0],
            _unweighted_norm_epsilon(module.norm),
            module.down_proj.weight.dtype,
            module.forget_gate_proj.weight.dtype,
            module.message_gate_proj.weight.dtype,
        )
        for module in model.modules()
        if isinstance(module, inkling2_loop_modeling.Inkling2LoopMessageGate)
    }


def warm_message_gates(model: nn.Module) -> None:
    """Compile both kernel pairs each CUDA message gate of ``model`` runs, so no step compiles one: its hidden states one
    query of a block residual's ``[..., Q, H]`` output at each query count of the model's block residuals, its message
    one of the message residual's. Rank-local, no collective; a no-op with the knob off."""
    if not fused_message_gate_enabled() or not torch.cuda.is_available():
        return
    layouts = [layout for layout in message_gate_layouts(model) if layout[0].type == "cuda"]
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    residuals = [module for module in model.modules() if isinstance(module, _ATTENTION_RESIDUAL_CLASSES)]
    hidden_stacks = {_residual_query_count(module) for module in residuals if not isinstance(module, message_residual)}
    message_stacks = {_residual_query_count(module) for module in residuals if isinstance(module, message_residual)}
    for layout in sorted(layouts, key=str):
        for hidden_stack in sorted(hidden_stacks):
            for message_stack in sorted(message_stacks):
                warm_message_gate_kernels(*layout, hidden_stack, message_stack)


def l2_clip_layouts(model: nn.Module) -> set[tuple[torch.device, torch.dtype, torch.dtype | None, int, int]]:
    """``(device, states dtype, scale dtype or None, heads, head dim)`` of each attention L2 clip of ``model``: the
    ``norm`` of a query, key or relative-bias projection, its states at the ``linear``'s dtype (the short convolution
    between the keys' linear and clip returns its input's dtype). Whether a scale trains is no part of it: the warm-up
    compiles each gradient set, as a LoRA run freezes the scales after load."""
    layouts = set()
    for module in model.modules():
        norm, linear = getattr(module, "norm", None), getattr(module, "linear", None)
        if linear is None:
            continue
        weight = linear.weight
        if isinstance(norm, _SCALED_L2_CLIP_CLASSES):
            heads, width = norm.scale.shape
            layouts.add((weight.device, weight.dtype, norm.scale.dtype, heads, width))
        elif isinstance(norm, _L2_CLIP_CLASSES):
            layouts.add((weight.device, weight.dtype, None, weight.shape[0] // module.head_dim, module.head_dim))
    return layouts


def warm_l2_clips(model: nn.Module) -> None:
    """Compile the L2 clip kernel pair each CUDA clip of ``model`` runs, so no step compiles one. Rank-local, no
    collective; a no-op with the knob off."""
    if not fused_l2_clip_enabled() or not torch.cuda.is_available():
        return
    for device, *layout in sorted(l2_clip_layouts(model), key=str):
        if device.type == "cuda":
            warm_l2_clip_kernels(device, *layout)


def output_gate_layouts(model: nn.Module) -> set[tuple[torch.device, torch.dtype, torch.dtype, int]]:
    """``(device, attention output dtype, gate logits dtype, width)`` of each gated output projection of ``model``: the
    attention output at the dtype and width ``linear`` takes, the logits at ``gate_proj``'s."""
    return {
        (
            module.linear.weight.device,
            module.linear.weight.dtype,
            module.gate_proj.weight.dtype,
            module.linear.weight.shape[1],
        )
        for module in model.modules()
        if isinstance(module, _GATED_OUTPUT_PROJECTION_CLASSES)
    }


def warm_output_gates(model: nn.Module) -> None:
    """Compile the output gate kernel pair each CUDA gated output projection of ``model`` runs, so no step compiles one.
    Rank-local, no collective; a no-op with the knob off."""
    if not fused_output_gate_enabled() or not torch.cuda.is_available():
        return
    for device, *layout in sorted(output_gate_layouts(model), key=str):
        if device.type == "cuda":
            warm_output_gate_kernels(device, *layout)


def short_convolution_layouts(model: nn.Module) -> set[tuple[torch.device, torch.dtype, int, int]]:
    """``(device, tap dtype, width, kernel size)`` of each static short convolution of ``model``."""
    return {
        (
            module.conv1d.weight.device,
            module.conv1d.weight.dtype,
            module.conv1d.weight.shape[0],
            module.conv_kernel_size,
        )
        for module in model.modules()
        if isinstance(module, _SHORT_CONVOLUTION_CLASSES)
    }


def dynamic_short_convolution_layouts(
    model: nn.Module,
) -> set[tuple[torch.device, torch.dtype, torch.dtype, int, int, int]]:
    """``(device, static tap dtype, weight_proj dtype, width, heads, kernel size)`` of each dynamic short convolution
    of ``model``."""
    return {
        (
            module.static_weight.device,
            module.static_weight.dtype,
            module.weight_proj.weight.dtype,
            module.static_weight.shape[1],
            module.num_heads,
            module.conv_kernel_size,
        )
        for module in model.modules()
        if isinstance(module, _DYNAMIC_SHORT_CONVOLUTION_CLASSES)
    }


def warm_short_convolutions(model: nn.Module) -> None:
    """Compile both short convolution kernel pairs each CUDA convolution of ``model`` runs, so no step compiles one:
    its states at the input embeddings' dtype and at fp32, its taps' gradient on and off. Rank-local, no collective; a
    no-op with the knob off or no input embeddings."""
    if not fused_short_convolution_enabled() or not torch.cuda.is_available():
        return
    static = [layout for layout in short_convolution_layouts(model) if layout[0].type == "cuda"]
    dynamic = [layout for layout in dynamic_short_convolution_layouts(model) if layout[0].type == "cuda"]
    get_input_embeddings = getattr(model, "get_input_embeddings", None)
    if not (static or dynamic) or get_input_embeddings is None:
        return
    hidden_dtypes = dict.fromkeys((get_input_embeddings().weight.dtype, torch.float32))
    for device, *layout in sorted(static, key=str):
        for hidden_dtype in hidden_dtypes:
            warm_short_convolution_kernels(device, hidden_dtype, *layout)
    for device, *layout in sorted(dynamic, key=str):
        for hidden_dtype in hidden_dtypes:
            warm_dynamic_short_convolution_kernels(device, hidden_dtype, *layout)


def warm_attention_sinks(model: nn.Module) -> None:
    """Compile the attention sink kernel pair each bf16 CUDA attention layer of ``model`` on ``inkling2_relative_flex``
    runs, so no step compiles one. Rank-local, no collective; a no-op with the knob off."""
    if not fused_attention_sink_enabled() or not torch.cuda.is_available():
        return
    for device, dtype, *layout in sorted(attention_sink_layouts(model), key=str):
        if device.type == "cuda" and dtype == torch.bfloat16:
            warm_attention_sink_kernels(device, dtype, *layout)


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once, and the load-time warm-ups of their kernels."""
    register_kernel_warmup(warm_softcapped_glu)
    register_kernel_warmup(warm_attention_residuals)
    register_kernel_warmup(warm_message_gates)
    register_kernel_warmup(warm_l2_clips)
    register_kernel_warmup(warm_output_gates)
    register_kernel_warmup(warm_short_convolutions)
    register_kernel_warmup(warm_attention_sinks)
    install_cuda_sink_forward(_cuda_sink_forward)
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    if message_residual.forward is not _message_attention_residual_forward:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    if message_residual.forward is not _message_attention_residual_forward:
        patch_layer_forward(message_residual, _message_attention_residual_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)
