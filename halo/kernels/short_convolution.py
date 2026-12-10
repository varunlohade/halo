"""Inkling 2's static and dynamic short convolutions, ``(conv(x * mask) + x) * s`` over ``[B, T, C]`` rows, as one Triton
kernel pair each, CUDA only: the forward sums the taps in fp32 registers, adds the residual, scales and casts once, and
on a packed ``[1, T]`` row drops each tap whose source token is another document's. Each backward rebuilds its terms
from the saved states and taps; tap gradients go through per-program fp32 partials, skipped for a frozen tap weight.
``HALO_FUSED_SHORT_CONVOLUTION=0`` keeps the eager ops."""

from __future__ import annotations

import math
from functools import cache

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_flag

_FUSED_SHORT_CONVOLUTION_ENABLED = env_flag("HALO_FUSED_SHORT_CONVOLUTION", True)
_BLOCK_T = 32
_BLOCK_C = 128
# Token blocks one backward program walks, so the tap-gradient partials are ``T / 256`` rows, not ``T / 32``.
_CHUNKS = 8
_WARPS = 4
# A padding mask whose product with fp32 states promotes past fp32 would not round as upstream's does.
_MASK_DTYPES = (torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
_MASK_DTYPES += (torch.float16, torch.bfloat16, torch.float32)


def fused_short_convolution_enabled() -> bool:
    return _FUSED_SHORT_CONVOLUTION_ENABLED


@cache
def _inverse_scale(n_terms: int) -> float:
    """``1 / sqrt(n_terms)`` rounded as torch's CUDA division by a Python scalar rounds it: the fp32 reciprocal of the
    fp32 divisor."""
    return (torch.ones((), dtype=torch.float32) / torch.tensor(math.sqrt(n_terms), dtype=torch.float32)).item()


def _windows(
    hidden: torch.Tensor, conv_mask: torch.Tensor | None, positions: torch.Tensor | None, kernel_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``hidden`` upcast (at least fp32) and ``[B, T, C, K]`` windows of the masked states, ``[..., l]`` the token
    ``l`` back: zero before the row's start and, with ``positions``, where ``positions[t] < l``."""
    states = hidden.float() if hidden.dtype != torch.float64 else hidden
    context = states if conv_mask is None else (states * conv_mask[:, :, None]).to(states.dtype)
    seq_len = context.shape[1]
    windows = torch.stack([F.pad(context, (0, 0, lag, 0))[:, :seq_len] for lag in range(kernel_size)], dim=-1)
    if positions is not None:
        reach = positions.reshape(-1)[:, None] >= torch.arange(kernel_size, device=positions.device)
        windows = windows * reach[None, :, None, :]
    return states, windows


def short_convolution_eager(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    conv_mask: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Upstream ``ShortConvolution``'s maths on CUDA, where ``causal_conv1d`` sums the fp32 states against the taps
    upcast: ``[B, T, C]`` ``hidden`` and ``[C, 1, K]`` taps, ``weight[:, 0, K - 1 - l]`` weighting the token ``l``
    back."""
    kernel_size = weight.shape[-1]
    states, windows = _windows(hidden, conv_mask, positions, kernel_size)
    taps = weight.to(states.dtype).reshape(weight.shape[0], kernel_size).flip(-1)
    out = (windows * taps).sum(-1)
    return ((out + states) / math.sqrt(kernel_size + 1)).to(hidden.dtype)


def dynamic_short_convolution_eager(
    hidden: torch.Tensor,
    dynamic_weights: torch.Tensor,
    static_weight: torch.Tensor,
    num_heads: int,
    conv_mask: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Upstream ``DynamicShortConvolution``'s maths: ``[B, T, C]`` ``hidden``, the ``[B, T, H * K]`` output of its
    ``weight_proj`` and its ``[K, C]`` static taps, ``static_weight[l]`` weighting the token ``l`` back."""
    kernel_size = static_weight.shape[0]
    batch, seq_len, width = hidden.shape
    states, windows = _windows(hidden, conv_mask, positions, kernel_size)
    dynamic = dynamic_weights.to(states.dtype).view(batch, seq_len, num_heads, 1, kernel_size)
    weights = static_weight.to(states.dtype).T.view(num_heads, width // num_heads, kernel_size) + dynamic
    windows = windows.reshape(batch, seq_len, num_heads, width // num_heads, kernel_size)
    out = (windows * weights).sum(-1).reshape(batch, seq_len, width)
    return ((out + states) / math.sqrt(2 * kernel_size + 1)).to(hidden.dtype)


def _valid(seq_len: int, kernel_size: int, positions: torch.Tensor | None, device: torch.device) -> torch.Tensor:
    """``[T, K]``: whether token ``t``'s tap at lag ``l`` reads a token of its own row and document."""
    index = torch.arange(seq_len, device=device)[:, None]
    lags = torch.arange(kernel_size, device=device)
    valid = index >= lags
    if positions is not None:
        valid = valid & (positions.reshape(-1)[:, None] >= lags)
    return valid


def _ahead(values: torch.Tensor, lag: int) -> torch.Tensor:
    """``[B, T, ...]`` ``values`` read ``lag`` tokens ahead, zero past the row's end."""
    return torch.cat([values[:, lag:], torch.zeros_like(values[:, :lag])], dim=1)


def short_convolution_closed_form(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    conv_mask: torch.Tensor | None,
    positions: torch.Tensor | None,
    grad_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The static pair's gradient in torch, term for term, for the CPU tests: ``(d_hidden, d_weight)``.

    With ``g = grad / sqrt(K + 1)`` and ``v[t, l]`` the tap's validity, ``dx[t] = g[t] + m[t] * sum_l w_l * v[t + l, l]
    * g[t + l]`` and ``dw_l = sum_t g[t] * (x * m)[t - l] * v[t, l]``."""
    batch, seq_len, width = hidden.shape
    kernel_size = weight.shape[-1]
    taps = weight.reshape(width, kernel_size).flip(-1).to(hidden.dtype)
    _, windows = _windows(hidden, conv_mask, positions, kernel_size)
    scaled = grad_out / math.sqrt(kernel_size + 1)
    valid = _valid(seq_len, kernel_size, positions, hidden.device).to(hidden.dtype)
    back = sum(taps[:, lag] * _ahead(scaled * valid[None, :, None, lag], lag) for lag in range(kernel_size))
    mask = 1 if conv_mask is None else conv_mask[:, :, None].to(hidden.dtype)
    d_hidden = scaled + mask * back
    d_taps = (scaled[..., None] * windows).sum((0, 1))
    return d_hidden, d_taps.flip(-1).reshape(weight.shape)


def dynamic_short_convolution_closed_form(
    hidden: torch.Tensor,
    dynamic_weights: torch.Tensor,
    static_weight: torch.Tensor,
    num_heads: int,
    conv_mask: torch.Tensor | None,
    positions: torch.Tensor | None,
    grad_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The dynamic pair's gradient in torch, term for term, for the CPU tests: ``(d_hidden, d_dynamic_weights,
    d_static_weight)``.

    With ``g = grad / sqrt(2K + 1)``, ``W[t, c, l] = static[l, c] + dynamic[t, head(c), l]`` and ``v[t, l]`` the tap's
    validity, ``dx[t] = g[t] + m[t] * sum_l W[t + l, l] * v[t + l, l] * g[t + l]``; both tap gradients sum
    ``g[t] * (x * m)[t - l] * v[t, l]``, the static one over tokens, the dynamic one over each head's channels."""
    batch, seq_len, width = hidden.shape
    kernel_size = static_weight.shape[0]
    _, windows = _windows(hidden, conv_mask, positions, kernel_size)
    dynamic = dynamic_weights.view(batch, seq_len, num_heads, 1, kernel_size)
    weights = (static_weight.T.view(num_heads, -1, kernel_size) + dynamic).reshape(batch, seq_len, width, kernel_size)
    scaled = grad_out / math.sqrt(2 * kernel_size + 1)
    valid = _valid(seq_len, kernel_size, positions, hidden.device).to(hidden.dtype)
    back = sum(_ahead(weights[..., lag] * scaled * valid[None, :, None, lag], lag) for lag in range(kernel_size))
    mask = 1 if conv_mask is None else conv_mask[:, :, None].to(hidden.dtype)
    d_hidden = scaled + mask * back
    products = scaled[..., None] * windows
    d_dynamic = products.view(batch, seq_len, num_heads, -1, kernel_size).sum(-2).reshape(dynamic_weights.shape)
    return d_hidden, d_dynamic, products.sum((0, 1)).T


@triton.jit
def _context(x_row, mask_row, src, cols, tap, col_mask, stride_xt, has_mask):
    """``[BLOCK_T, BLOCK_C]`` masked fp32 states at tokens ``src``, zero where ``tap`` is off."""
    offsets = src.to(tl.int64)[:, None] * stride_xt + cols[None, :]
    x = tl.load(x_row + offsets, mask=tap[:, None] & col_mask[None, :], other=0.0).to(tl.float32)
    keep = tl.load(mask_row + src, mask=tap & (has_mask != 0), other=1.0)
    return x * keep[:, None]


# ``seq_len`` and the batch strides change every step and the two flags take 1; specialized, each would compile its own
# binary.
_RUNTIME = ["seq_len", "stride_xb", "stride_mb", "has_mask", "has_positions"]


@triton.jit(do_not_specialize=_RUNTIME)
def _static_fwd_kernel(
    x_ptr,
    w_ptr,
    mask_ptr,
    pos_ptr,
    out_ptr,
    seq_len,
    width,
    stride_xb,
    stride_xt,
    stride_mb,
    has_mask,
    has_positions,
    inv_scale,
    K: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # int64, as row * stride can exceed 2**31.
    b = tl.program_id(2).to(tl.int64)
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    in_seq = t < seq_len
    col_mask = cols < width
    x_row = x_ptr + b * stride_xb
    mask_row = mask_ptr + b * stride_mb
    pos = tl.load(pos_ptr + t, mask=in_seq & (has_positions != 0), other=K)
    acc = tl.zeros([BLOCK_T, BLOCK_C], tl.float32)
    # Oldest tap first, as causal_conv1d sums them.
    for j in tl.static_range(K):
        lag = K - 1 - j
        src = t - lag
        context = _context(
            x_row, mask_row, src, cols, in_seq & (src >= 0) & (pos >= lag), col_mask, stride_xt, has_mask
        )
        w = tl.load(w_ptr + cols * K + j, mask=col_mask, other=0.0).to(tl.float32)
        acc += w[None, :] * context
    here = in_seq[:, None] & col_mask[None, :]
    x = tl.load(x_row + t.to(tl.int64)[:, None] * stride_xt + cols[None, :], mask=here, other=0.0).to(tl.float32)
    out = (acc + x) * inv_scale
    out_offsets = (b * seq_len + t)[:, None] * width + cols[None, :]
    tl.store(out_ptr + out_offsets, out.to(out_ptr.dtype.element_ty), mask=here)


@triton.jit(do_not_specialize=_RUNTIME)
def _static_bwd_kernel(
    x_ptr,
    w_ptr,
    mask_ptr,
    pos_ptr,
    dout_ptr,
    dx_ptr,
    dw_ptr,
    seq_len,
    width,
    stride_xb,
    stride_xt,
    stride_mb,
    has_mask,
    has_positions,
    inv_scale,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
    CHUNKS: tl.constexpr,
    NEED_DW: tl.constexpr,
):
    b = tl.program_id(2).to(tl.int64)
    pid_t = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    col_mask = cols < width
    x_row = x_ptr + b * stride_xb
    mask_row = mask_ptr + b * stride_mb
    taps = tl.arange(0, K_PAD)
    dw = tl.zeros([K_PAD, BLOCK_C], tl.float32)
    for chunk in tl.static_range(CHUNKS):
        t = (pid_t * CHUNKS + chunk) * BLOCK_T + tl.arange(0, BLOCK_T)
        in_seq = t < seq_len
        here = in_seq[:, None] & col_mask[None, :]
        rows = (b * seq_len + t)[:, None] * width
        scaled = tl.load(dout_ptr + rows + cols[None, :], mask=here, other=0.0).to(tl.float32) * inv_scale
        # The outputs that read token t: output t + l through its tap at lag l.
        back = tl.zeros([BLOCK_T, BLOCK_C], tl.float32)
        for j in tl.static_range(K):
            lag = K - 1 - j
            dst = t + lag
            reads = dst < seq_len
            pos_dst = tl.load(pos_ptr + dst, mask=reads & (has_positions != 0), other=K)
            reads = reads & (pos_dst >= lag)
            dst_offsets = (b * seq_len + dst)[:, None] * width + cols[None, :]
            g = tl.load(dout_ptr + dst_offsets, mask=reads[:, None] & col_mask[None, :], other=0.0).to(tl.float32)
            w = tl.load(w_ptr + cols * K + j, mask=col_mask, other=0.0).to(tl.float32)
            back += w[None, :] * (g * inv_scale)
        keep = tl.load(mask_row + t, mask=in_seq & (has_mask != 0), other=1.0)
        dx = scaled + keep[:, None] * back
        tl.store(dx_ptr + rows + cols[None, :], dx.to(dx_ptr.dtype.element_ty), mask=here)
        if NEED_DW:
            pos = tl.load(pos_ptr + t, mask=in_seq & (has_positions != 0), other=K)
            for j in tl.static_range(K):
                lag = K - 1 - j
                src = t - lag
                tap = in_seq & (src >= 0) & (pos >= lag)
                context = _context(x_row, mask_row, src, cols, tap, col_mask, stride_xt, has_mask)
                dw += tl.where(taps[:, None] == j, tl.sum(scaled * context, axis=0)[None, :], 0.0)
    if NEED_DW:
        partial = b * tl.num_programs(0) + pid_t
        dw_offsets = partial * width * K + cols[None, :] * K + taps[:, None]
        tl.store(dw_ptr + dw_offsets, dw, mask=(taps[:, None] < K) & col_mask[None, :])


@triton.jit(do_not_specialize=[*_RUNTIME, "stride_db"])
def _dynamic_fwd_kernel(
    x_ptr,
    dyn_ptr,
    s_ptr,
    mask_ptr,
    pos_ptr,
    out_ptr,
    seq_len,
    width,
    head_dim,
    stride_xb,
    stride_xt,
    stride_db,
    stride_dt,
    stride_mb,
    has_mask,
    has_positions,
    inv_scale,
    K: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(2).to(tl.int64)
    head = tl.program_id(1)
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    lanes = tl.arange(0, BLOCK_D)
    col_mask = lanes < head_dim
    cols = head * head_dim + lanes
    in_seq = t < seq_len
    x_row = x_ptr + b * stride_xb
    mask_row = mask_ptr + b * stride_mb
    dyn_rows = dyn_ptr + b * stride_db + t.to(tl.int64) * stride_dt + head * K
    pos = tl.load(pos_ptr + t, mask=in_seq & (has_positions != 0), other=K)
    acc = tl.zeros([BLOCK_T, BLOCK_D], tl.float32)
    for lag in tl.static_range(K):
        src = t - lag
        context = _context(
            x_row, mask_row, src, cols, in_seq & (src >= 0) & (pos >= lag), col_mask, stride_xt, has_mask
        )
        static = tl.load(s_ptr + lag * width + cols, mask=col_mask, other=0.0).to(tl.float32)
        dynamic = tl.load(dyn_rows + lag, mask=in_seq, other=0.0).to(tl.float32)
        acc += (static[None, :] + dynamic[:, None]) * context
    here = in_seq[:, None] & col_mask[None, :]
    x = tl.load(x_row + t.to(tl.int64)[:, None] * stride_xt + cols[None, :], mask=here, other=0.0).to(tl.float32)
    out = (acc + x) * inv_scale
    out_offsets = (b * seq_len + t)[:, None] * width + cols[None, :]
    tl.store(out_ptr + out_offsets, out.to(out_ptr.dtype.element_ty), mask=here)


@triton.jit(do_not_specialize=[*_RUNTIME, "stride_db"])
def _dynamic_bwd_kernel(
    x_ptr,
    dyn_ptr,
    s_ptr,
    mask_ptr,
    pos_ptr,
    dout_ptr,
    dx_ptr,
    ddyn_ptr,
    ds_ptr,
    seq_len,
    width,
    head_dim,
    dyn_width,
    stride_xb,
    stride_xt,
    stride_db,
    stride_dt,
    stride_mb,
    has_mask,
    has_positions,
    inv_scale,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
    CHUNKS: tl.constexpr,
    NEED_DSTATIC: tl.constexpr,
):
    b = tl.program_id(2).to(tl.int64)
    head = tl.program_id(1)
    pid_t = tl.program_id(0)
    lanes = tl.arange(0, BLOCK_D)
    col_mask = lanes < head_dim
    cols = head * head_dim + lanes
    x_row = x_ptr + b * stride_xb
    mask_row = mask_ptr + b * stride_mb
    dyn_row = dyn_ptr + b * stride_db + head * K
    taps = tl.arange(0, K_PAD)
    ds = tl.zeros([K_PAD, BLOCK_D], tl.float32)
    for chunk in tl.static_range(CHUNKS):
        t = (pid_t * CHUNKS + chunk) * BLOCK_T + tl.arange(0, BLOCK_T)
        in_seq = t < seq_len
        here = in_seq[:, None] & col_mask[None, :]
        rows = (b * seq_len + t)[:, None] * width
        scaled = tl.load(dout_ptr + rows + cols[None, :], mask=here, other=0.0).to(tl.float32) * inv_scale
        back = tl.zeros([BLOCK_T, BLOCK_D], tl.float32)
        for lag in tl.static_range(K):
            dst = t + lag
            reads = dst < seq_len
            pos_dst = tl.load(pos_ptr + dst, mask=reads & (has_positions != 0), other=K)
            static = tl.load(s_ptr + lag * width + cols, mask=col_mask, other=0.0).to(tl.float32)
            dynamic = tl.load(dyn_row + dst.to(tl.int64) * stride_dt + lag, mask=reads, other=0.0).to(tl.float32)
            reads = reads & (pos_dst >= lag)
            dst_offsets = (b * seq_len + dst)[:, None] * width + cols[None, :]
            g = tl.load(dout_ptr + dst_offsets, mask=reads[:, None] & col_mask[None, :], other=0.0).to(tl.float32)
            back += (static[None, :] + dynamic[:, None]) * (g * inv_scale)
        keep = tl.load(mask_row + t, mask=in_seq & (has_mask != 0), other=1.0)
        dx = scaled + keep[:, None] * back
        tl.store(dx_ptr + rows + cols[None, :], dx.to(dx_ptr.dtype.element_ty), mask=here)
        pos = tl.load(pos_ptr + t, mask=in_seq & (has_positions != 0), other=K)
        ddyn_rows = ddyn_ptr + (b * seq_len + t) * dyn_width + head * K
        for lag in tl.static_range(K):
            src = t - lag
            tap = in_seq & (src >= 0) & (pos >= lag)
            products = scaled * _context(x_row, mask_row, src, cols, tap, col_mask, stride_xt, has_mask)
            tl.store(ddyn_rows + lag, tl.sum(products, axis=1).to(ddyn_ptr.dtype.element_ty), mask=in_seq)
            if NEED_DSTATIC:
                ds += tl.where(taps[:, None] == lag, tl.sum(products, axis=0)[None, :], 0.0)
    if NEED_DSTATIC:
        partial = b * tl.num_programs(0) + pid_t
        ds_offsets = partial * K * width + taps[:, None] * width + cols[None, :]
        tl.store(ds_ptr + ds_offsets, ds, mask=(taps[:, None] < K) & col_mask[None, :])


def _tokens(hidden: torch.Tensor, *taps: torch.Tensor) -> torch.Tensor:
    """``[B, T, C]`` with unit channel stride; any row and token strides. The taps sit on the states' device."""
    if hidden.dim() != 3:
        raise ValueError(f"short convolution states must be [batch, tokens, channels], got {tuple(hidden.shape)}")
    if any(t.device != hidden.device for t in taps):
        raise ValueError(
            f"short convolution taps on {[str(t.device) for t in taps]} for states on {hidden.device}: an offloaded "
            "convolution runs with HALO_FUSED_SHORT_CONVOLUTION=0"
        )
    return hidden if hidden.stride(-1) == 1 else hidden.contiguous()


def _row_markers(
    hidden: torch.Tensor, conv_mask: torch.Tensor | None, positions: torch.Tensor | None, mask_needs_grad: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """The fp32 ``[B, T]`` padding mask and the int64 ``[T]`` positions the kernels read, empty when absent. A mask
    that wants a gradient is refused: the backwards give it none."""
    batch, seq_len, _ = hidden.shape
    if conv_mask is None:
        mask = torch.empty(0, device=hidden.device, dtype=torch.float32)
    else:
        if mask_needs_grad:
            raise ValueError(
                "conv_mask requires grad: the fused short convolution's backward gives the padding mask no gradient; "
                "a differentiable mask runs with HALO_FUSED_SHORT_CONVOLUTION=0"
            )
        if conv_mask.dtype not in _MASK_DTYPES:
            raise ValueError(f"conv_mask of dtype {conv_mask.dtype}: the fused short convolution takes {_MASK_DTYPES}")
        mask = conv_mask.to(torch.float32).expand(batch, seq_len)
        if mask.stride(-1) != 1:
            mask = mask.contiguous()
    if positions is None:
        return mask, torch.empty(0, device=hidden.device, dtype=torch.int64)
    if positions.numel() != seq_len or batch != 1:
        raise ValueError(
            f"positions of shape {tuple(positions.shape)} for states {tuple(hidden.shape)}: the taps stop at document "
            "starts on one packed [1, N] row only."
        )
    return mask, positions.reshape(-1).to(torch.int64).contiguous()


def _partials(n_programs: int, batch: int, *shape: int, device: torch.device) -> torch.Tensor:
    return torch.empty(n_programs * batch, *shape, device=device, dtype=torch.float32)


class _FusedShortConvolution(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, conv_mask, positions):
        x = _tokens(hidden, weight)
        batch, seq_len, width = x.shape
        kernel_size = weight.shape[-1]
        if weight.shape != (width, 1, kernel_size):
            raise ValueError(f"taps of shape {tuple(weight.shape)} for {width} channels: expected [C, 1, K]")
        taps = weight.contiguous()
        mask, pos = _row_markers(x, conv_mask, positions, ctx.needs_input_grad[2])
        out = torch.empty((batch, seq_len, width), device=x.device, dtype=x.dtype)
        inv_scale = _inverse_scale(kernel_size + 1)
        if out.numel():
            grid = (triton.cdiv(seq_len, _BLOCK_T), triton.cdiv(width, _BLOCK_C), batch)
            _static_fwd_kernel[grid](
                x,
                taps,
                mask,
                pos,
                out,
                seq_len,
                width,
                x.stride(0),
                x.stride(1),
                mask.stride(0) if mask.numel() else 0,
                int(conv_mask is not None),
                int(positions is not None),
                inv_scale,
                K=kernel_size,
                BLOCK_T=_BLOCK_T,
                BLOCK_C=_BLOCK_C,
                num_warps=_WARPS,
            )
        ctx.save_for_backward(x, taps, mask, pos)
        ctx.flags = (int(conv_mask is not None), int(positions is not None), inv_scale)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, taps, mask, pos = ctx.saved_tensors
        has_mask, has_positions, inv_scale = ctx.flags
        batch, seq_len, width = x.shape
        kernel_size = taps.shape[-1]
        need_dw = ctx.needs_input_grad[1]
        dx = torch.empty((batch, seq_len, width), device=x.device, dtype=x.dtype)
        n_programs = triton.cdiv(seq_len, _BLOCK_T * _CHUNKS)
        dw = _partials(n_programs if need_dw else 0, batch, width, kernel_size, device=x.device)
        if dx.numel():
            _static_bwd_kernel[(n_programs, triton.cdiv(width, _BLOCK_C), batch)](
                x,
                taps,
                mask,
                pos,
                grad_out.contiguous(),
                dx,
                dw,
                seq_len,
                width,
                x.stride(0),
                x.stride(1),
                mask.stride(0) if mask.numel() else 0,
                has_mask,
                has_positions,
                inv_scale,
                K=kernel_size,
                K_PAD=triton.next_power_of_2(kernel_size),
                BLOCK_T=_BLOCK_T,
                BLOCK_C=_BLOCK_C,
                CHUNKS=_CHUNKS,
                NEED_DW=need_dw,
                num_warps=_WARPS,
            )
        d_weight = dw.sum(0).to(taps.dtype).view(width, 1, kernel_size) if need_dw else None
        return dx, d_weight, None, None


def _head_tile(head_dim: int) -> tuple[int, int]:
    """``(BLOCK_T, BLOCK_D)``: one head's channels, padded to a power of two, over about 4096 elements."""
    block_d = triton.next_power_of_2(head_dim)
    return max(1, min(64, 4096 // block_d)), block_d


class _FusedDynamicShortConvolution(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, dynamic_weights, static_weight, num_heads, conv_mask, positions):
        x = _tokens(hidden, dynamic_weights, static_weight)
        batch, seq_len, width = x.shape
        kernel_size = static_weight.shape[0]
        if static_weight.shape != (kernel_size, width) or width % num_heads:
            raise ValueError(
                f"static taps of shape {tuple(static_weight.shape)} and {num_heads} heads for {width} channels: "
                "expected [K, C] with C a multiple of the heads"
            )
        if dynamic_weights.shape != (batch, seq_len, num_heads * kernel_size):
            raise ValueError(
                f"dynamic taps of shape {tuple(dynamic_weights.shape)}: expected {(batch, seq_len, num_heads * kernel_size)}"
            )
        dyn = dynamic_weights if dynamic_weights.stride(-1) == 1 else dynamic_weights.contiguous()
        static = static_weight.contiguous()
        mask, pos = _row_markers(x, conv_mask, positions, ctx.needs_input_grad[4])
        head_dim = width // num_heads
        block_t, block_d = _head_tile(head_dim)
        out = torch.empty((batch, seq_len, width), device=x.device, dtype=x.dtype)
        inv_scale = _inverse_scale(2 * kernel_size + 1)
        if out.numel():
            _dynamic_fwd_kernel[(triton.cdiv(seq_len, block_t), num_heads, batch)](
                x,
                dyn,
                static,
                mask,
                pos,
                out,
                seq_len,
                width,
                head_dim,
                x.stride(0),
                x.stride(1),
                dyn.stride(0),
                dyn.stride(1),
                mask.stride(0) if mask.numel() else 0,
                int(conv_mask is not None),
                int(positions is not None),
                inv_scale,
                K=kernel_size,
                BLOCK_T=block_t,
                BLOCK_D=block_d,
                num_warps=_WARPS,
            )
        ctx.save_for_backward(x, dyn, static, mask, pos)
        ctx.flags = (num_heads, int(conv_mask is not None), int(positions is not None), inv_scale)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, dyn, static, mask, pos = ctx.saved_tensors
        num_heads, has_mask, has_positions, inv_scale = ctx.flags
        batch, seq_len, width = x.shape
        kernel_size = static.shape[0]
        head_dim = width // num_heads
        block_t, block_d = _head_tile(head_dim)
        need_ds = ctx.needs_input_grad[2]
        dx = torch.empty((batch, seq_len, width), device=x.device, dtype=x.dtype)
        ddyn = torch.empty((batch, seq_len, num_heads * kernel_size), device=x.device, dtype=dyn.dtype)
        n_programs = triton.cdiv(seq_len, block_t * _CHUNKS)
        ds = _partials(n_programs if need_ds else 0, batch, kernel_size, width, device=x.device)
        if dx.numel():
            _dynamic_bwd_kernel[(n_programs, num_heads, batch)](
                x,
                dyn,
                static,
                mask,
                pos,
                grad_out.contiguous(),
                dx,
                ddyn,
                ds,
                seq_len,
                width,
                head_dim,
                num_heads * kernel_size,
                x.stride(0),
                x.stride(1),
                dyn.stride(0),
                dyn.stride(1),
                mask.stride(0) if mask.numel() else 0,
                has_mask,
                has_positions,
                inv_scale,
                K=kernel_size,
                K_PAD=triton.next_power_of_2(kernel_size),
                BLOCK_T=block_t,
                BLOCK_D=block_d,
                CHUNKS=_CHUNKS,
                NEED_DSTATIC=need_ds,
                num_warps=_WARPS,
            )
        d_static = ds.sum(0).to(static.dtype) if need_ds else None
        return dx, ddyn if ctx.needs_input_grad[1] else None, d_static, None, None, None


def fused_short_convolution(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    conv_mask: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """:func:`short_convolution_eager` on the kernel pair."""
    return _FusedShortConvolution.apply(hidden, weight, conv_mask, positions)


def fused_dynamic_short_convolution(
    hidden: torch.Tensor,
    dynamic_weights: torch.Tensor,
    static_weight: torch.Tensor,
    num_heads: int,
    conv_mask: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """:func:`dynamic_short_convolution_eager` on the kernel pair."""
    return _FusedDynamicShortConvolution.apply(hidden, dynamic_weights, static_weight, num_heads, conv_mask, positions)


def warm_short_convolution_kernels(
    device: torch.device, hidden_dtype: torch.dtype, weight_dtype: torch.dtype, width: int, kernel_size: int
) -> None:
    """Compile the static pair, forward and backward with and without the taps' gradient, for ``[B, T, width]``
    states at ``hidden_dtype`` and taps at ``weight_dtype``. The padding mask and the positions are runtime flags, so
    one binary covers both. Rank-local."""
    hidden = torch.zeros(1, 2, width, device=device, dtype=hidden_dtype, requires_grad=True)
    for weight_grad in (True, False):
        weight = torch.zeros(width, 1, kernel_size, device=device, dtype=weight_dtype, requires_grad=weight_grad)
        out = fused_short_convolution(hidden, weight)
        torch.autograd.grad(out, (hidden, weight) if weight_grad else (hidden,), torch.ones_like(out))


def warm_dynamic_short_convolution_kernels(
    device: torch.device,
    hidden_dtype: torch.dtype,
    static_dtype: torch.dtype,
    dynamic_dtype: torch.dtype,
    width: int,
    num_heads: int,
    kernel_size: int,
) -> None:
    """Compile the dynamic pair, forward and backward with and without the static taps' gradient, for ``[B, T,
    width]`` states at ``hidden_dtype``, static taps at ``static_dtype`` and projected taps at ``dynamic_dtype``.
    Rank-local."""
    hidden = torch.zeros(1, 2, width, device=device, dtype=hidden_dtype, requires_grad=True)
    dynamic = torch.zeros(1, 2, num_heads * kernel_size, device=device, dtype=dynamic_dtype, requires_grad=True)
    for static_grad in (True, False):
        static = torch.zeros(kernel_size, width, device=device, dtype=static_dtype, requires_grad=static_grad)
        out = fused_dynamic_short_convolution(hidden, dynamic, static, num_heads)
        inputs = (hidden, dynamic, static) if static_grad else (hidden, dynamic)
        torch.autograd.grad(out, inputs, torch.ones_like(out))
