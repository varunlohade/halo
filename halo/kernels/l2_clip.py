"""Inkling 2's L2 clip of each attention head vector, ``y * min(threshold / (||y|| + 1e-6), 1)`` in fp32 with
``y = x`` (``L2Clip``) or ``y = x * scale`` (``ScaledL2Clip``), as one Triton kernel pair: the forward reads each
``[..., H, D]`` head vector once and writes it at the input's dtype, the backward rebuilds the norm from the saved
input and sums the scale's gradient as Triton's layer-norm tutorial sums ``dw``, through per-program fp32 partial rows
and no atomics. ``HALO_FUSED_L2_CLIP=0`` keeps upstream's ops."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag

_FUSED_L2_CLIP_ENABLED = env_flag("HALO_FUSED_L2_CLIP", True)
# Upstream's ``norm + 1e-6``.
_EPS = 1e-6
# Elements of one program's ``[tokens, head dim]`` tile, which one head vector must fit, and its most tokens.
_TILE = 4096
_MAX_TOKENS = 128
# Rows of the scale gradient's partial buffer, one per backward program of a head; their fixed-order sum repeats bit for
# bit, which atomics would not.
_MAX_PARTS = 256
_WARPS = 4


def fused_l2_clip_enabled() -> bool:
    return _FUSED_L2_CLIP_ENABLED


def l2_clip_eager(hidden_states: torch.Tensor, scale: torch.Tensor | None, threshold: float) -> torch.Tensor:
    """Upstream's maths op for op: ``Inkling2L2Clip`` without ``scale``, ``Inkling2ScaledL2Clip`` with it. Torch
    computes ``threshold / t`` as ``t.reciprocal() * threshold``."""
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.float()
    if scale is not None:
        hidden_states = hidden_states * scale.float()
    norm = torch.linalg.vector_norm(hidden_states, dim=-1, keepdim=True)
    return (hidden_states * (threshold / (norm + _EPS)).clamp(max=1.0)).to(input_dtype)


def l2_clip_closed_form(
    hidden_states: torch.Tensor, scale: torch.Tensor | None, threshold: float, grad_out: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The backward in torch, term for term as the kernel computes it, for the CPU tests: ``(d_hidden, d_scale)``.

    With ``n = ||y||``, ``r = 1 / (n + eps)``, ``f = threshold * r`` and ``c = min(f, 1)``: ``dy = g * c + y * k``
    where ``k = -threshold * r^2 * (g . y) / n`` while ``f <= 1`` (clamp passes its gradient at equality) and ``n > 0``,
    else 0 (the norm's gradient at zero is zero). ``dx = dy * scale``, ``dscale = sum over tokens of dy * x``."""
    x = hidden_states
    y = x * scale if scale is not None else x
    norm = y.square().sum(-1, keepdim=True).sqrt()
    r = (norm + _EPS).reciprocal()
    f = r * threshold
    c = f.clamp(max=1.0)
    df = torch.where(f <= 1.0, (grad_out * y).sum(-1, keepdim=True), 0.0)
    dn = -(df * threshold) * (r * r)
    k = torch.where(norm == 0, 0.0, dn / norm)
    dy = grad_out * c + y * k
    if scale is None:
        return dy, None
    return dy * scale, (dy * x).reshape(-1, *scale.shape).sum(0)


def _tile(width: int) -> tuple[int, int]:
    block_d = triton.next_power_of_2(width)
    return block_d, min(_MAX_TOKENS, _TILE // block_d)


# ``n_tokens`` changes every step; specialized, each class of it would compile its own binary.
@triton.jit(do_not_specialize=["n_tokens"])
def _l2_clip_fwd_kernel(
    x_ptr,
    scale_ptr,
    out_ptr,
    n_tokens,
    n_heads,
    width,
    threshold,
    stride_t,
    stride_h,
    HAS_SCALE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    # int64, as tokens * stride can exceed 2**31.
    tokens = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    head = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    col_mask = cols < width
    mask = (tokens < n_tokens)[:, None] & col_mask[None, :]
    x = tl.load(x_ptr + tokens[:, None] * stride_t + head * stride_h + cols[None, :], mask=mask, other=0.0)
    y = x.to(tl.float32)
    if HAS_SCALE:
        y = y * tl.load(scale_ptr + head * width + cols, mask=col_mask, other=0.0).to(tl.float32)[None, :]
    norm = tl.sqrt_rn(tl.sum(y * y, 1))
    factor = tl.div_rn(1.0, norm + 1e-6) * threshold
    clip = tl.where(factor > 1.0, 1.0, factor)
    out = y * clip[:, None]
    out_offsets = tokens[:, None] * n_heads * width + head * width + cols[None, :]
    tl.store(out_ptr + out_offsets, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_tokens", "n_parts"])
def _l2_clip_bwd_kernel(
    x_ptr,
    scale_ptr,
    dout_ptr,
    dx_ptr,
    dscale_partial_ptr,
    n_tokens,
    n_parts,
    n_heads,
    width,
    threshold,
    stride_t,
    stride_h,
    stride_dout_t,
    stride_dout_h,
    HAS_SCALE: tl.constexpr,
    X_GRAD: tl.constexpr,
    SCALE_GRAD: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    part = tl.program_id(0)
    head = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    col_mask = cols < width
    if HAS_SCALE:
        s = tl.load(scale_ptr + head * width + cols, mask=col_mask, other=0.0).to(tl.float32)[None, :]
    dscale = tl.zeros([BLOCK_D], tl.float32)
    for block in range(part, tl.cdiv(n_tokens, BLOCK_T), n_parts):
        tokens = block.to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
        mask = (tokens < n_tokens)[:, None] & col_mask[None, :]
        x = tl.load(x_ptr + tokens[:, None] * stride_t + head * stride_h + cols[None, :], mask=mask, other=0.0)
        x = x.to(tl.float32)
        dout_offsets = tokens[:, None] * stride_dout_t + head * stride_dout_h + cols[None, :]
        g = tl.load(dout_ptr + dout_offsets, mask=mask, other=0.0).to(tl.float32)
        y = x * s if HAS_SCALE else x
        norm = tl.sqrt_rn(tl.sum(y * y, 1))
        r = tl.div_rn(1.0, norm + 1e-6)
        factor = r * threshold
        clip = tl.where(factor > 1.0, 1.0, factor)
        # clamp(max=1) passes its gradient where factor <= 1, equality included.
        dfactor = tl.where(factor <= 1.0, tl.sum(g * y, 1), 0.0)
        dnorm = -(dfactor * threshold) * (r * r)
        # The norm's gradient y / ||y|| is zero at a zero vector.
        k = tl.where(norm == 0.0, 0.0, tl.div_rn(dnorm, tl.where(norm == 0.0, 1.0, norm)))
        dy = g * clip[:, None] + y * k[:, None]
        if HAS_SCALE:
            if SCALE_GRAD:
                dscale += tl.sum(dy * x, 0)
            dx = dy * s
        else:
            dx = dy
        if X_GRAD:
            dx_offsets = tokens[:, None] * n_heads * width + head * width + cols[None, :]
            tl.store(dx_ptr + dx_offsets, dx.to(dx_ptr.dtype.element_ty), mask=mask)
    if SCALE_GRAD:
        tl.store(dscale_partial_ptr + (part * n_heads + head) * width + cols, dscale, mask=col_mask)


def _heads(t: torch.Tensor) -> torch.Tensor:
    """A ``[..., H, D]`` tensor as ``[T, H, D]`` with unit column stride; a strided last dim is copied first."""
    if t.stride(-1) != 1:
        t = t.contiguous()
    return t.reshape(-1, *t.shape[-2:])


class _FusedL2Clip(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states: torch.Tensor, scale: torch.Tensor | None, threshold: float) -> torch.Tensor:
        x = _heads(hidden_states)
        n_tokens, n_heads, width = x.shape
        out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        block_d, block_t = _tile(width)
        if out.numel():
            _l2_clip_fwd_kernel[(triton.cdiv(n_tokens, block_t), n_heads)](
                x,
                x if scale is None else scale,
                out,
                n_tokens,
                n_heads,
                width,
                threshold,
                x.stride(0),
                x.stride(1),
                HAS_SCALE=scale is not None,
                BLOCK_T=block_t,
                BLOCK_D=block_d,
                num_warps=_WARPS,
            )
        ctx.save_for_backward(x, scale)
        ctx.threshold = threshold
        ctx.shape = hidden_states.shape
        return out.view(hidden_states.shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, scale = ctx.saved_tensors
        n_tokens, n_heads, width = x.shape
        x_grad = ctx.needs_input_grad[0]
        scale_grad = scale is not None and ctx.needs_input_grad[1]
        block_d, block_t = _tile(width)
        n_blocks = triton.cdiv(n_tokens, block_t)
        n_parts = min(n_blocks, _MAX_PARTS) if scale_grad else n_blocks
        dx = torch.empty_like(x, memory_format=torch.contiguous_format) if x_grad else None
        partial = torch.empty((n_parts, n_heads, width), device=x.device, dtype=torch.float32) if scale_grad else None
        if x.numel():
            dout = _heads(grad_out)
            _l2_clip_bwd_kernel[(n_parts, n_heads)](
                x,
                x if scale is None else scale,
                dout,
                x if dx is None else dx,
                x if partial is None else partial,
                n_tokens,
                n_parts,
                n_heads,
                width,
                ctx.threshold,
                x.stride(0),
                x.stride(1),
                dout.stride(0),
                dout.stride(1),
                HAS_SCALE=scale is not None,
                X_GRAD=x_grad,
                SCALE_GRAD=scale_grad,
                BLOCK_T=block_t,
                BLOCK_D=block_d,
                num_warps=_WARPS,
            )
        d_hidden = dx.view(ctx.shape) if x_grad else None
        # The sum over no rows is zero, as the gradient of no tokens is.
        d_scale = partial.sum(0).to(scale.dtype) if scale_grad else None
        return d_hidden, d_scale, None


def fused_l2_clip(hidden_states: torch.Tensor, scale: torch.Tensor | None, threshold: float) -> torch.Tensor:
    """:func:`l2_clip_eager` on the kernel pair: ``[..., H, D]`` states, ``scale`` ``[H, D]`` or None, the result at
    the states' dtype."""
    heads, width = hidden_states.shape[-2:]
    if width > _TILE:
        raise ValueError(f"head dim {width} exceeds the L2 clip kernel's one-tile limit of {_TILE}")
    if scale is not None:
        if scale.shape != (heads, width):
            raise ValueError(f"scale {tuple(scale.shape)} must be [heads, head dim] = {(heads, width)}")
        if not scale.is_contiguous():
            raise ValueError("the L2 clip kernel reads a contiguous scale")
    return _FusedL2Clip.apply(hidden_states, scale, float(threshold))


def warm_l2_clip_kernels(
    device: torch.device, dtype: torch.dtype, scale_dtype: torch.dtype | None, n_heads: int, width: int
) -> None:
    """Compile the kernel pair, forward and backward, for ``[..., n_heads, width]`` states at ``dtype`` and a scale at
    ``scale_dtype`` (None: no scale). Triton specializes the backward on which gradients it writes, and which a step
    needs can change after load: a LoRA run freezes the scale, frozen layers below a clip leave its states without
    one. A scaled clip so compiles each set a backward can run: states and scale, states alone, scale alone.
    Rank-local."""
    grad_sets = ((True, False),) if scale_dtype is None else ((True, True), (True, False), (False, True))
    for states_grad, scale_grad in grad_sets:
        states = torch.zeros(2, n_heads, width, device=device, dtype=dtype, requires_grad=states_grad)
        scale = None
        if scale_dtype is not None:
            scale = torch.ones(n_heads, width, device=device, dtype=scale_dtype, requires_grad=scale_grad)
        out = fused_l2_clip(states, scale, 1.0)
        leaves = [leaf for leaf in (states, scale) if leaf is not None and leaf.requires_grad]
        torch.autograd.grad(out, leaves, torch.ones_like(out))
