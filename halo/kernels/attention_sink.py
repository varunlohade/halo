"""The sink of Inkling 2's attention on FlexAttention's output: the output scaled by ``sigmoid(lse - sink)``, the share
of the softmax mass its keys keep, and handed over token-major, as one Triton kernel pair, CUDA only. The backward
rebuilds the share from the saved inputs. ``HALO_FUSED_ATTENTION_SINK=0`` keeps the eager ops."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag

_FUSED_ATTENTION_SINK_ENABLED = env_flag("HALO_FUSED_ATTENTION_SINK", True)
# Tokens of one head per program.
_BLOCK_T = 32
_WARPS = 4


def fused_attention_sink_enabled() -> bool:
    return _FUSED_ATTENTION_SINK_ENABLED


def attention_sink_eager(attended: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor) -> torch.Tensor:
    """``[B, H, T, D]`` ``attended`` scaled in fp32 by ``sigmoid(lse - sinks)``, as contiguous ``[B, T, H, D]`` at its
    own dtype; fp32 ``lse`` ``[B, H, T]``, ``sinks`` ``[B, H, T, 1]``."""
    share = torch.sigmoid(lse - sinks.squeeze(-1).float())
    scaled = (attended.float() * share.unsqueeze(-1)).to(attended.dtype)
    return scaled.transpose(1, 2).contiguous()


def attention_sink_closed_form(
    attended: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor, grad_out: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The backward in torch, term for term as the kernel computes it, for the CPU tests: ``(d_attended, d_lse,
    d_sinks)``.

    With ``s = sigmoid(lse - sink)`` and ``g`` the gradient: ``d_attended = g * s``, ``d_lse = (g . attended) * (1 - s)
    * s`` and ``d_sink = -d_lse``. An ``lse`` of -inf gives ``s = 0``, so three finite zeros."""
    grad_out = grad_out.transpose(1, 2)
    share = torch.sigmoid(lse - sinks.squeeze(-1))
    d_lse = (grad_out * attended).sum(-1) * ((1 - share) * share)
    return grad_out * share.unsqueeze(-1), d_lse, -d_lse.unsqueeze(-1)


# The token count and the strides it sets change every step; specialized, each class of them would compile its own
# binary.
_RUNTIME_ARGUMENTS = [
    "n_tokens",
    "stride_x_b",
    "stride_x_h",
    "stride_x_t",
    "stride_lse_b",
    "stride_lse_h",
    "stride_lse_t",
    "stride_sinks_b",
    "stride_sinks_h",
    "stride_sinks_t",
]


@triton.jit(do_not_specialize=_RUNTIME_ARGUMENTS)
def _sink_fwd_kernel(
    x_ptr,
    lse_ptr,
    sinks_ptr,
    out_ptr,
    n_tokens,
    n_heads,
    width,
    stride_x_b,
    stride_x_h,
    stride_x_t,
    stride_lse_b,
    stride_lse_h,
    stride_lse_t,
    stride_sinks_b,
    stride_sinks_h,
    stride_sinks_t,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    # int64, as the offsets can exceed 2**31.
    tokens = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    head = tl.program_id(1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    token_mask = tokens < n_tokens
    mask = token_mask[:, None] & (cols < width)[None, :]
    lse = tl.load(lse_ptr + batch * stride_lse_b + head * stride_lse_h + tokens * stride_lse_t, mask=token_mask)
    sink = tl.load(
        sinks_ptr + batch * stride_sinks_b + head * stride_sinks_h + tokens * stride_sinks_t, mask=token_mask
    )
    share = tl.sigmoid(lse - sink.to(tl.float32))
    x_offsets = batch * stride_x_b + head * stride_x_h + tokens[:, None] * stride_x_t + cols[None, :]
    out = tl.load(x_ptr + x_offsets, mask=mask).to(tl.float32) * share[:, None]
    out_offsets = ((batch * n_tokens + tokens[:, None]) * n_heads + head) * width + cols[None, :]
    tl.store(out_ptr + out_offsets, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=_RUNTIME_ARGUMENTS)
def _sink_bwd_kernel(
    x_ptr,
    lse_ptr,
    sinks_ptr,
    dout_ptr,
    dx_ptr,
    dlse_ptr,
    dsinks_ptr,
    n_tokens,
    n_heads,
    width,
    stride_x_b,
    stride_x_h,
    stride_x_t,
    stride_lse_b,
    stride_lse_h,
    stride_lse_t,
    stride_sinks_b,
    stride_sinks_h,
    stride_sinks_t,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    tokens = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    head = tl.program_id(1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    token_mask = tokens < n_tokens
    mask = token_mask[:, None] & (cols < width)[None, :]
    lse = tl.load(lse_ptr + batch * stride_lse_b + head * stride_lse_h + tokens * stride_lse_t, mask=token_mask)
    sink = tl.load(
        sinks_ptr + batch * stride_sinks_b + head * stride_sinks_h + tokens * stride_sinks_t, mask=token_mask
    )
    share = tl.sigmoid(lse - sink.to(tl.float32))
    dout_offsets = ((batch * n_tokens + tokens[:, None]) * n_heads + head) * width + cols[None, :]
    # Zero past the row, so the sum over a head vector reads its own columns alone.
    dout = tl.load(dout_ptr + dout_offsets, mask=mask, other=0.0).to(tl.float32)
    x_offsets = batch * stride_x_b + head * stride_x_h + tokens[:, None] * stride_x_t + cols[None, :]
    x = tl.load(x_ptr + x_offsets, mask=mask, other=0.0).to(tl.float32)
    dlse = tl.sum(dout * x, 1) * ((1.0 - share) * share)
    cells = (batch * n_heads + head) * n_tokens + tokens
    # A ``None`` gradient is a constant the compile drops.
    if dx_ptr is not None:
        dx = (dout * share[:, None]).to(dx_ptr.dtype.element_ty)
        tl.store(dx_ptr + cells[:, None] * width + cols[None, :], dx, mask=mask)
    if dlse_ptr is not None:
        tl.store(dlse_ptr + cells, dlse, mask=token_mask)
    if dsinks_ptr is not None:
        tl.store(dsinks_ptr + cells, (-dlse).to(dsinks_ptr.dtype.element_ty), mask=token_mask)


def _launch(shape: torch.Size) -> tuple[tuple[int, int, int], dict]:
    batch, heads, tokens, width = shape
    grid = (triton.cdiv(tokens, _BLOCK_T), heads, batch)
    return grid, {"BLOCK_T": _BLOCK_T, "BLOCK_D": triton.next_power_of_2(width), "num_warps": _WARPS}


def _runtime_arguments(attended: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor) -> tuple[int, ...]:
    _, heads, tokens, width = attended.shape
    return (tokens, heads, width, *attended.stride()[:3], *lse.stride(), *sinks.stride()[:3])


class _FusedAttentionSink(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attended: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor) -> torch.Tensor:
        batch, heads, tokens, width = attended.shape
        out = torch.empty((batch, tokens, heads, width), device=attended.device, dtype=attended.dtype)
        if out.numel():
            grid, options = _launch(attended.shape)
            _sink_fwd_kernel[grid](attended, lse, sinks, out, *_runtime_arguments(attended, lse, sinks), **options)
        ctx.save_for_backward(attended, lse, sinks)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        saved = ctx.saved_tensors
        grads = [
            torch.empty(t.shape, device=t.device, dtype=t.dtype) if needed else None
            for t, needed in zip(saved, ctx.needs_input_grad, strict=True)
        ]
        if grad_out.numel():
            grid, options = _launch(saved[0].shape)
            _sink_bwd_kernel[grid](*saved, grad_out.contiguous(), *grads, *_runtime_arguments(*saved), **options)
        return tuple(grads)


def fused_attention_sink(attended: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor) -> torch.Tensor:
    """:func:`attention_sink_eager` on the kernel pair. Any strides but a head vector's, whose columns are adjacent."""
    batch, heads, tokens, _ = attended.shape
    if lse.shape != (batch, heads, tokens) or sinks.shape != (batch, heads, tokens, 1):
        raise ValueError(
            f"lse {tuple(lse.shape)} and sinks {tuple(sinks.shape)} must hold one value per head and token of "
            f"{tuple(attended.shape)}"
        )
    if lse.dtype != torch.float32:
        raise ValueError(f"the attention sink kernel reads FlexAttention's fp32 normalizers, got {lse.dtype}")
    if attended.stride(-1) != 1:
        raise ValueError(f"the attention sink kernel reads unit-stride head vectors, got strides {attended.stride()}")
    return _FusedAttentionSink.apply(attended, lse, sinks)


def warm_attention_sink_kernels(
    device: torch.device, dtype: torch.dtype, sinks_dtype: torch.dtype, heads: int, width: int
) -> None:
    """Compile the kernel pair, forward and backward, for ``heads`` head vectors of ``width`` at ``dtype`` and sinks at
    ``sinks_dtype``. Triton specializes the backward on which gradients it writes: FlexAttention's output and normalizer
    need theirs together, the sinks may train with them, without them or not at all, as a LoRA run sets after load.
    Rank-local."""
    for attended_grad, sinks_grad in ((True, True), (True, False), (False, True)):
        attended = torch.zeros(1, heads, 2, width, device=device, dtype=dtype, requires_grad=attended_grad)
        lse = torch.zeros(1, heads, 2, device=device, requires_grad=attended_grad)
        sinks = torch.zeros(1, heads, 2, 1, device=device, dtype=sinks_dtype, requires_grad=sinks_grad)
        out = fused_attention_sink(attended, lse, sinks)
        leaves = [leaf for leaf in (attended, lse, sinks) if leaf.requires_grad]
        torch.autograd.grad(out, leaves, torch.ones_like(out))
