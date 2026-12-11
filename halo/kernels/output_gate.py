"""Inkling 2's attention output gate, ``a * sigmoid(z)`` in fp32, as one Triton kernel pair between the output
projection's two linears: the forward reads the attention output and the gate logits once and writes the product at the
attention output's dtype, the backward rebuilds the gate from the saved inputs. ``HALO_FUSED_OUTPUT_GATE=0`` keeps
upstream's ops."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import exp

from halo.env import env_flag
from halo.kernels.elementwise_rows import as_rows, resolve_row_launch

_FUSED_OUTPUT_GATE_ENABLED = env_flag("HALO_FUSED_OUTPUT_GATE", True)


def fused_output_gate_enabled() -> bool:
    return _FUSED_OUTPUT_GATE_ENABLED


def output_gate_eager(attn_output: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    """Upstream's maths op for op, between ``gate_proj`` and ``linear``."""
    return (attn_output.float() * torch.sigmoid(logits.float())).to(attn_output.dtype)


def output_gate_closed_form(
    attn_output: torch.Tensor, logits: torch.Tensor, grad_out: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The backward in torch, term for term as the kernel computes it, for the tests: ``(d_attn_output, d_logits)``,
    ``g * s`` and ``(g * a) * (1 - s) * s`` with ``s = sigmoid(z)``."""
    gate = torch.sigmoid(logits)
    return grad_out * gate, grad_out * attn_output * (1 - gate) * gate


@triton.jit
def _gate(logits):
    # Torch's sigmoid: libdevice's exp and a correctly rounded division, where ``tl.sigmoid`` approximates both.
    return tl.div_rn(1.0, 1.0 + exp(-logits))


# ``n_rows`` changes every step; specialized, each class of it would compile its own binary.
@triton.jit(do_not_specialize=["n_rows"])
def _output_gate_fwd_kernel(
    attn_ptr,
    logits_ptr,
    out_ptr,
    n_rows,
    width,
    stride_attn,
    stride_logits,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    # int64, as rows * stride can exceed 2**31.
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        attn = tl.load(attn_ptr + row * stride_attn + cols, mask=mask).to(tl.float32)
        gate = _gate(tl.load(logits_ptr + row * stride_logits + cols, mask=mask).to(tl.float32))
        tl.store(out_ptr + row * width + cols, (attn * gate).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _output_gate_bwd_kernel(
    attn_ptr,
    logits_ptr,
    dout_ptr,
    dattn_ptr,
    dlogits_ptr,
    n_rows,
    width,
    stride_attn,
    stride_logits,
    ATTN_GRAD: tl.constexpr,
    LOGITS_GRAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        out_cols = row * width + cols
        gate = _gate(tl.load(logits_ptr + row * stride_logits + cols, mask=mask).to(tl.float32))
        dout = tl.load(dout_ptr + out_cols, mask=mask).to(tl.float32)
        if ATTN_GRAD:
            tl.store(dattn_ptr + out_cols, (dout * gate).to(dattn_ptr.dtype.element_ty), mask=mask)
        if LOGITS_GRAD:
            attn = tl.load(attn_ptr + row * stride_attn + cols, mask=mask).to(tl.float32)
            # Autograd's order: the product's fp32 gradient, then torch's ``sigmoid_backward``, rounded once at the end.
            dlogits = (dout * attn) * (1.0 - gate) * gate
            tl.store(dlogits_ptr + out_cols, dlogits.to(dlogits_ptr.dtype.element_ty), mask=mask)


class _FusedOutputGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_output: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        attn2d, logits2d = as_rows(attn_output), as_rows(logits)
        n_rows, width = attn2d.shape
        out = torch.empty((n_rows, width), device=attn2d.device, dtype=attn2d.dtype)
        if n_rows:
            grid, tile = resolve_row_launch(n_rows, width)
            _output_gate_fwd_kernel[grid](
                attn2d, logits2d, out, n_rows, width, attn2d.stride(0), logits2d.stride(0), **tile
            )
        ctx.save_for_backward(attn2d, logits2d)
        ctx.shape = attn_output.shape
        return out.view(attn_output.shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        attn2d, logits2d = ctx.saved_tensors
        n_rows, width = attn2d.shape
        attn_grad, logits_grad = ctx.needs_input_grad
        dattn = torch.empty((n_rows, width), device=attn2d.device, dtype=attn2d.dtype) if attn_grad else None
        dlogits = torch.empty((n_rows, width), device=attn2d.device, dtype=logits2d.dtype) if logits_grad else None
        if n_rows:
            grid, tile = resolve_row_launch(n_rows, width)
            _output_gate_bwd_kernel[grid](
                attn2d,
                logits2d,
                grad_out.reshape(n_rows, width).contiguous(),
                attn2d if dattn is None else dattn,
                logits2d if dlogits is None else dlogits,
                n_rows,
                width,
                attn2d.stride(0),
                logits2d.stride(0),
                ATTN_GRAD=attn_grad,
                LOGITS_GRAD=logits_grad,
                **tile,
            )
        return tuple(grad if grad is None else grad.view(ctx.shape) for grad in (dattn, dlogits))


def fused_output_gate(attn_output: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    """:func:`output_gate_eager` on the kernel pair; the two inputs share their ``[..., W]`` shape."""
    if attn_output.shape != logits.shape:
        raise ValueError(f"attn_output {tuple(attn_output.shape)} and logits {tuple(logits.shape)} must match")
    return _FusedOutputGate.apply(attn_output, logits)


def warm_output_gate_kernels(device: torch.device, dtype: torch.dtype, logits_dtype: torch.dtype, width: int) -> None:
    """Compile the kernel pair, forward and backward, for a ``[..., width]`` attention output at ``dtype`` and gate
    logits at ``logits_dtype``. Triton specializes the backward on which gradients it writes, and which a step needs is
    set after load: a LoRA run freezes both linears' weights, and a layer with nothing trained below it leaves the
    logits or the attention output without a gradient. So it compiles every set: both, the attention output's alone,
    the logits' alone. Rank-local."""
    for attn_grad, logits_grad in ((True, True), (True, False), (False, True)):
        attn_output = torch.zeros(2, width, device=device, dtype=dtype, requires_grad=attn_grad)
        logits = torch.zeros(2, width, device=device, dtype=logits_dtype, requires_grad=logits_grad)
        out = fused_output_gate(attn_output, logits)
        torch.autograd.grad(out, [leaf for leaf in (attn_output, logits) if leaf.requires_grad], torch.ones_like(out))
