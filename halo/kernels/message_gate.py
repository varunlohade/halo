"""Inkling-2-Mini's message gate, ``(1 - tanh(f)) * h + tanh(g) * m``, as two Triton kernel pairs around its three
projections, CUDA only. The input pair normalizes ``h`` and ``m`` into the projection's ``[h | m]`` input in one pass;
the mix pair reads both gate logits, ``h`` and ``m`` once. Each backward rebuilds its terms from the saved inputs.
``HALO_FUSED_MESSAGE_GATE=0`` keeps the eager ops."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.env import env_flag

_FUSED_MESSAGE_GATE_ENABLED = env_flag("HALO_FUSED_MESSAGE_GATE", True)
# Columns one program holds per pass, a power of two as ``tl.arange`` takes; the width is a runtime argument.
_CHUNK = 1024
_WARPS = 4


def fused_message_gate_enabled() -> bool:
    return _FUSED_MESSAGE_GATE_ENABLED


def gate_input_eager(hidden: torch.Tensor, message: torch.Tensor, eps: float, dtype: torch.dtype) -> torch.Tensor:
    """Upstream's maths: the weightless norms of ``[..., H]`` ``hidden`` and ``message`` in fp32, side by side as the
    ``[..., 2H]`` input of the down projection at its weight's ``dtype``."""
    hidden, message = hidden.float(), message.float()
    normed = [x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) for x in (hidden, message)]
    return torch.cat(normed, dim=-1).to(dtype)


def gate_mix_eager(
    forget: torch.Tensor, gain: torch.Tensor, hidden: torch.Tensor, message: torch.Tensor
) -> torch.Tensor:
    """Upstream's maths: the fp32 mix of ``hidden`` and ``message`` under the tanh of the two gate logits."""
    return (1 - torch.tanh(forget.float())) * hidden + torch.tanh(gain.float()) * message


def gate_input_closed_form(
    hidden: torch.Tensor, message: torch.Tensor, eps: float, grad_out: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The input pair's gradient in torch, term for term, for the CPU tests: ``(d_hidden, d_message)``.

    With ``r = rsqrt(mean(x^2) + eps)`` and ``n = x * r``, ``dx = r * dn - x * r^3 * (x . dn) / H``."""
    width = hidden.shape[-1]
    grads = []
    for x, dn in zip((hidden, message), grad_out.split(width, dim=-1), strict=True):
        rstd = torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
        grads.append(rstd * dn - x * rstd**3 * (x * dn).sum(-1, keepdim=True) / width)
    return grads[0], grads[1]


def gate_mix_closed_form(
    forget: torch.Tensor, gain: torch.Tensor, hidden: torch.Tensor, message: torch.Tensor, grad_out: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The mix pair's gradient in torch, term for term, for the CPU tests: ``(d_forget, d_gain, d_hidden,
    d_message)``."""
    tanh_forget, tanh_gain = torch.tanh(forget), torch.tanh(gain)
    d_forget = -grad_out * hidden * (1 - tanh_forget * tanh_forget)
    d_gain = grad_out * message * (1 - tanh_gain * tanh_gain)
    return d_forget, d_gain, grad_out * (1 - tanh_forget), grad_out * tanh_gain


@triton.jit
def _input_fwd_kernel(
    hidden_ptr,
    message_ptr,
    out_ptr,
    width,
    eps,
    stride_h,
    stride_m,
    CHUNK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    lanes = tl.arange(0, CHUNK)
    squares_h = tl.zeros([CHUNK], tl.float32)
    squares_m = tl.zeros([CHUNK], tl.float32)
    for start in range(0, width, CHUNK):
        cols = start + lanes
        cmask = cols < width
        h = tl.load(hidden_ptr + row * stride_h + cols, mask=cmask, other=0.0).to(tl.float32)
        m = tl.load(message_ptr + row * stride_m + cols, mask=cmask, other=0.0).to(tl.float32)
        squares_h += h * h
        squares_m += m * m
    r_h = tl.math.rsqrt(tl.sum(squares_h, 0) / width + eps)
    r_m = tl.math.rsqrt(tl.sum(squares_m, 0) / width + eps)
    out_row = out_ptr + row * 2 * width
    for start in range(0, width, CHUNK):
        cols = start + lanes
        cmask = cols < width
        h = tl.load(hidden_ptr + row * stride_h + cols, mask=cmask, other=0.0).to(tl.float32)
        m = tl.load(message_ptr + row * stride_m + cols, mask=cmask, other=0.0).to(tl.float32)
        tl.store(out_row + cols, (h * r_h).to(out_ptr.dtype.element_ty), mask=cmask)
        tl.store(out_row + width + cols, (m * r_m).to(out_ptr.dtype.element_ty), mask=cmask)


@triton.jit
def _input_bwd_kernel(
    hidden_ptr,
    message_ptr,
    dout_ptr,
    dhidden_ptr,
    dmessage_ptr,
    width,
    eps,
    stride_h,
    stride_m,
    CHUNK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    lanes = tl.arange(0, CHUNK)
    dout_row = dout_ptr + row * 2 * width
    squares_h = tl.zeros([CHUNK], tl.float32)
    squares_m = tl.zeros([CHUNK], tl.float32)
    dots_h = tl.zeros([CHUNK], tl.float32)
    dots_m = tl.zeros([CHUNK], tl.float32)
    # Pass 1: each half's norm scale and x . dn.
    for start in range(0, width, CHUNK):
        cols = start + lanes
        cmask = cols < width
        h = tl.load(hidden_ptr + row * stride_h + cols, mask=cmask, other=0.0).to(tl.float32)
        m = tl.load(message_ptr + row * stride_m + cols, mask=cmask, other=0.0).to(tl.float32)
        dn_h = tl.load(dout_row + cols, mask=cmask, other=0.0).to(tl.float32)
        dn_m = tl.load(dout_row + width + cols, mask=cmask, other=0.0).to(tl.float32)
        squares_h += h * h
        squares_m += m * m
        dots_h += h * dn_h
        dots_m += m * dn_m
    r_h = tl.math.rsqrt(tl.sum(squares_h, 0) / width + eps)
    r_m = tl.math.rsqrt(tl.sum(squares_m, 0) / width + eps)
    c_h = r_h * r_h * r_h * tl.sum(dots_h, 0) / width
    c_m = r_m * r_m * r_m * tl.sum(dots_m, 0) / width
    # Pass 2: dx = r * dn - x * r^3 * (x . dn) / H.
    for start in range(0, width, CHUNK):
        cols = start + lanes
        cmask = cols < width
        h = tl.load(hidden_ptr + row * stride_h + cols, mask=cmask, other=0.0).to(tl.float32)
        m = tl.load(message_ptr + row * stride_m + cols, mask=cmask, other=0.0).to(tl.float32)
        dn_h = tl.load(dout_row + cols, mask=cmask, other=0.0).to(tl.float32)
        dn_m = tl.load(dout_row + width + cols, mask=cmask, other=0.0).to(tl.float32)
        tl.store(dhidden_ptr + row * width + cols, (r_h * dn_h - h * c_h).to(dhidden_ptr.dtype.element_ty), mask=cmask)
        tl.store(
            dmessage_ptr + row * width + cols, (r_m * dn_m - m * c_m).to(dmessage_ptr.dtype.element_ty), mask=cmask
        )


# ``n_rows`` changes every step; specialized, each class of it would compile its own binary.
@triton.jit(do_not_specialize=["n_rows"])
def _mix_fwd_kernel(
    forget_ptr,
    gain_ptr,
    hidden_ptr,
    message_ptr,
    out_ptr,
    n_rows,
    width,
    stride_f,
    stride_g,
    stride_h,
    stride_m,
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
        tanh_f = tanh(tl.load(forget_ptr + row * stride_f + cols, mask=mask).to(tl.float32))
        tanh_g = tanh(tl.load(gain_ptr + row * stride_g + cols, mask=mask).to(tl.float32))
        h = tl.load(hidden_ptr + row * stride_h + cols, mask=mask).to(tl.float32)
        m = tl.load(message_ptr + row * stride_m + cols, mask=mask).to(tl.float32)
        out = (1.0 - tanh_f) * h + tanh_g * m
        tl.store(out_ptr + row * width + cols, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _mix_bwd_kernel(
    forget_ptr,
    gain_ptr,
    hidden_ptr,
    message_ptr,
    dout_ptr,
    dforget_ptr,
    dgain_ptr,
    dhidden_ptr,
    dmessage_ptr,
    n_rows,
    width,
    stride_f,
    stride_g,
    stride_h,
    stride_m,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        tanh_f = tanh(tl.load(forget_ptr + row * stride_f + cols, mask=mask).to(tl.float32))
        tanh_g = tanh(tl.load(gain_ptr + row * stride_g + cols, mask=mask).to(tl.float32))
        h = tl.load(hidden_ptr + row * stride_h + cols, mask=mask).to(tl.float32)
        m = tl.load(message_ptr + row * stride_m + cols, mask=mask).to(tl.float32)
        dout = tl.load(dout_ptr + row * width + cols, mask=mask).to(tl.float32)
        dforget = dout * h * (tanh_f * tanh_f - 1.0)
        dgain = dout * m * (1.0 - tanh_g * tanh_g)
        dhidden = dout * (1.0 - tanh_f)
        dmessage = dout * tanh_g
        out_cols = row * width + cols
        tl.store(dforget_ptr + out_cols, dforget.to(dforget_ptr.dtype.element_ty), mask=mask)
        tl.store(dgain_ptr + out_cols, dgain.to(dgain_ptr.dtype.element_ty), mask=mask)
        tl.store(dhidden_ptr + out_cols, dhidden.to(dhidden_ptr.dtype.element_ty), mask=mask)
        tl.store(dmessage_ptr + out_cols, dmessage.to(dmessage_ptr.dtype.element_ty), mask=mask)


def _mix_launch(n_rows: int, width: int) -> tuple[tuple[int, int], dict]:
    block_m, rows = (1024, 4) if width <= 1024 else (512, 8)
    return (triton.cdiv(n_rows, rows), triton.cdiv(width, block_m)), {"BLOCK_M": block_m, "ROWS": rows}


def _rows(t: torch.Tensor) -> torch.Tensor:
    """A ``[..., W]`` tensor as ``[R, W]`` rows with unit column stride; one message of the ``[..., 4, W]`` stack
    keeps its row stride."""
    if t.stride(-1) != 1:
        t = t.contiguous()
    return t.reshape(-1, t.shape[-1])


class _FusedGateInput(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden: torch.Tensor, message: torch.Tensor, eps: float, dtype: torch.dtype) -> torch.Tensor:
        hidden2d, message2d = _rows(hidden), _rows(message)
        n_rows, width = hidden2d.shape
        out = torch.empty((n_rows, 2 * width), device=hidden.device, dtype=dtype)
        if n_rows:
            _input_fwd_kernel[(n_rows,)](
                hidden2d,
                message2d,
                out,
                width,
                eps,
                hidden2d.stride(0),
                message2d.stride(0),
                CHUNK=_CHUNK,
                num_warps=_WARPS,
            )
        ctx.save_for_backward(hidden2d, message2d)
        ctx.eps = eps
        ctx.shapes = (hidden.shape, message.shape)
        return out.view(*hidden.shape[:-1], 2 * width)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        hidden2d, message2d = ctx.saved_tensors
        n_rows, width = hidden2d.shape
        dhidden = torch.empty((n_rows, width), device=hidden2d.device, dtype=hidden2d.dtype)
        dmessage = torch.empty((n_rows, width), device=message2d.device, dtype=message2d.dtype)
        if n_rows:
            _input_bwd_kernel[(n_rows,)](
                hidden2d,
                message2d,
                grad_out.reshape(n_rows, 2 * width).contiguous(),
                dhidden,
                dmessage,
                width,
                ctx.eps,
                hidden2d.stride(0),
                message2d.stride(0),
                CHUNK=_CHUNK,
                num_warps=_WARPS,
            )
        return dhidden.view(ctx.shapes[0]), dmessage.view(ctx.shapes[1]), None, None


class _FusedGateMix(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, forget: torch.Tensor, gain: torch.Tensor, hidden: torch.Tensor, message: torch.Tensor
    ) -> torch.Tensor:
        rows = [_rows(t) for t in (forget, gain, hidden, message)]
        n_rows, width = rows[2].shape
        out = torch.empty((n_rows, width), device=hidden.device, dtype=torch.float32)
        if n_rows:
            grid, tile = _mix_launch(n_rows, width)
            _mix_fwd_kernel[grid](*rows, out, n_rows, width, *(t.stride(0) for t in rows), **tile)
        ctx.save_for_backward(*rows)
        ctx.shape = hidden.shape
        return out.view(hidden.shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        rows = ctx.saved_tensors
        n_rows, width = rows[2].shape
        grads = [torch.empty((n_rows, width), device=t.device, dtype=t.dtype) for t in rows]
        if n_rows:
            grid, tile = _mix_launch(n_rows, width)
            _mix_bwd_kernel[grid](
                *rows,
                grad_out.reshape(n_rows, width).contiguous(),
                *grads,
                n_rows,
                width,
                *(t.stride(0) for t in rows),
                **tile,
            )
        return tuple(grad.view(ctx.shape) for grad in grads)


def fused_gate_input(hidden: torch.Tensor, message: torch.Tensor, eps: float, dtype: torch.dtype) -> torch.Tensor:
    """:func:`gate_input_eager` on the kernel pair; ``hidden`` and ``message`` share their shape."""
    if hidden.shape != message.shape:
        raise ValueError(f"hidden {tuple(hidden.shape)} and message {tuple(message.shape)} must match")
    return _FusedGateInput.apply(hidden, message, float(eps), dtype)


def fused_gate_mix(
    forget: torch.Tensor, gain: torch.Tensor, hidden: torch.Tensor, message: torch.Tensor
) -> torch.Tensor:
    """:func:`gate_mix_eager` on the kernel pair; the four inputs share their shape, the result is fp32."""
    if not forget.shape == gain.shape == hidden.shape == message.shape:
        raise ValueError(
            f"forget {tuple(forget.shape)}, gain {tuple(gain.shape)}, hidden {tuple(hidden.shape)} and message "
            f"{tuple(message.shape)} must match"
        )
    return _FusedGateMix.apply(forget, gain, hidden, message)


def warm_message_gate_kernels(
    device: torch.device,
    width: int,
    eps: float,
    input_dtype: torch.dtype,
    forget_dtype: torch.dtype,
    gain_dtype: torch.dtype,
    hidden_stack: int,
    message_stack: int,
) -> None:
    """Compile both kernel pairs, forward and backward, for the down projection's input at ``input_dtype`` and the two
    gate logits at ``forget_dtype`` and ``gain_dtype``, with fp32 ``hidden`` and ``message`` read as each slot of a
    ``[2, hidden_stack, width]`` and a ``[2, message_stack, width]`` stack, as the loop unbinds them: Triton specializes
    a launch on its row strides and pointer alignment. Rank-local."""
    hidden_states = torch.zeros(2, hidden_stack, width, device=device, requires_grad=True)
    messages = torch.zeros(2, message_stack, width, device=device, requires_grad=True)
    for hidden_slot in range(hidden_stack):
        for message_slot in range(message_stack):
            hidden, message = hidden_states[:, hidden_slot], messages[:, message_slot]
            forget = torch.zeros(2, width, device=device, dtype=forget_dtype, requires_grad=True)
            gain = torch.zeros(2, width, device=device, dtype=gain_dtype, requires_grad=True)
            gate_input = fused_gate_input(hidden, message, eps, input_dtype)
            mixed = fused_gate_mix(forget, gain, hidden, message)
            torch.autograd.grad(
                (gate_input, mixed),
                (hidden_states, messages, forget, gain),
                (torch.ones_like(gate_input), torch.ones_like(mixed)),
            )
