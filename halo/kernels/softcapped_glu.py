"""Inkling 2's softcapped SwiGLU, ``tanh(g/c_g)*c_g * sigmoid(g) * tanh(u/c_u)*c_u``, as one Triton kernel pair. It
reads ``gate`` and ``up`` once, computes in fp32 registers and casts once; the backward rebuilds the tanhs and the
sigmoid from the saved inputs. The family patch installs it as the upstream module's ``forward``, so every caller of
``act_fn`` runs it. ``HALO_FUSED_SOFTCAPPED_GLU=0`` keeps upstream's ops."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.env import env_flag

_FUSED_SOFTCAPPED_GLU_ENABLED = env_flag("HALO_FUSED_SOFTCAPPED_GLU", True)


def fused_softcapped_glu_enabled() -> bool:
    return _FUSED_SOFTCAPPED_GLU_ENABLED


def softcapped_silu_mul_eager(
    gate: torch.Tensor, up: torch.Tensor, gate_softcap: float, up_softcap: float
) -> torch.Tensor:
    """``Inkling2SoftcappedSwiGLU.forward`` op for op: the sigmoid sees the raw gate, the product runs in fp32."""
    input_dtype = gate.dtype
    gate, up = gate.float(), up.float()
    capped_gate = torch.tanh(gate / gate_softcap) * gate_softcap
    capped_up = torch.tanh(up / up_softcap) * up_softcap
    return (capped_gate * torch.sigmoid(gate) * capped_up).to(input_dtype)


def _launch(n_rows: int, width: int) -> tuple[tuple[int, int], dict]:
    block_m, rows = (1024, 4) if width <= 1024 else (512, 8)
    return (triton.cdiv(n_rows, rows), triton.cdiv(width, block_m)), {"BLOCK_M": block_m, "ROWS": rows}


@triton.jit
def _terms(gate, up, gate_softcap, up_softcap):
    tanh_gate = tanh(gate / gate_softcap)
    tanh_up = tanh(up / up_softcap)
    s = tl.sigmoid(gate)
    activated = tanh_gate * gate_softcap * s
    return activated, tanh_up * up_softcap, tanh_gate, tanh_up, s


# ``n_rows`` changes every step; specialized, each class of it would compile its own binary.
@triton.jit(do_not_specialize=["n_rows"])
def _fwd_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    gate_softcap,
    up_softcap,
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
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask).to(tl.float32)
        up = tl.load(up_ptr + row * stride_up + cols, mask=mask).to(tl.float32)
        activated, up_c, _, _, _ = _terms(gate, up, gate_softcap, up_softcap)
        out = activated * up_c
        tl.store(out_ptr + row * width + cols, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _bwd_kernel(
    gate_ptr,
    up_ptr,
    dout_ptr,
    dgate_ptr,
    dup_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    gate_softcap,
    up_softcap,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask).to(tl.float32)
        up = tl.load(up_ptr + row * stride_up + cols, mask=mask).to(tl.float32)
        dout = tl.load(dout_ptr + row * width + cols, mask=mask).to(tl.float32)
        activated, up_c, tanh_gate, tanh_up, s = _terms(gate, up, gate_softcap, up_softcap)
        # d/dg [c_g*tanh(g/c_g)*s] = sech^2(g/c_g)*s + activated*(1 - s); d/du [c_u*tanh(u/c_u)] = sech^2(u/c_u).
        dgate = dout * up_c * ((1.0 - tanh_gate * tanh_gate) * s + activated * (1.0 - s))
        dup = dout * activated * (1.0 - tanh_up * tanh_up)
        tl.store(dgate_ptr + row * width + cols, dgate.to(dgate_ptr.dtype.element_ty), mask=mask)
        tl.store(dup_ptr + row * width + cols, dup.to(dup_ptr.dtype.element_ty), mask=mask)


def _rows(t: torch.Tensor) -> torch.Tensor:
    """A ``[..., W]`` tensor as ``[R, W]`` rows with unit column stride; a ``chunk`` half keeps its row stride."""
    if t.stride(-1) != 1:
        t = t.contiguous()
    if t.dim() != 2:
        t = t.reshape(-1, t.shape[-1])
    return t


class _FusedSoftcappedGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor, gate_softcap: float, up_softcap: float) -> torch.Tensor:
        shape = gate.shape
        gate2d, up2d = _rows(gate), _rows(up)
        n_rows, width = gate2d.shape
        out = torch.empty((n_rows, width), device=gate.device, dtype=gate.dtype)
        if n_rows:
            grid, tile = _launch(n_rows, width)
            _fwd_kernel[grid](
                gate2d, up2d, out, n_rows, width, gate2d.stride(0), up2d.stride(0), gate_softcap, up_softcap, **tile
            )
        ctx.save_for_backward(gate2d, up2d)
        ctx.caps = (gate_softcap, up_softcap)
        ctx.shape = shape
        return out.view(shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate2d, up2d = ctx.saved_tensors
        n_rows, width = gate2d.shape
        dgate = torch.empty((n_rows, width), device=gate2d.device, dtype=gate2d.dtype)
        dup = torch.empty_like(dgate)
        if n_rows:
            grid, tile = _launch(n_rows, width)
            _bwd_kernel[grid](
                gate2d,
                up2d,
                grad_out.contiguous().view(n_rows, width),
                dgate,
                dup,
                n_rows,
                width,
                gate2d.stride(0),
                up2d.stride(0),
                *ctx.caps,
                **tile,
            )
        return dgate.view(ctx.shape), dup.view(ctx.shape), None, None


def fused_softcapped_silu_mul(
    gate: torch.Tensor, up: torch.Tensor, gate_softcap: float, up_softcap: float
) -> torch.Tensor:
    """The fused combine; ``gate`` and ``up`` share shape and dtype, the result has both."""
    if gate.shape != up.shape or gate.dtype != up.dtype:
        raise ValueError(f"gate {tuple(gate.shape)} {gate.dtype} and up {tuple(up.shape)} {up.dtype} must match")
    return _FusedSoftcappedGLU.apply(gate, up, float(gate_softcap), float(up_softcap))


def warm_softcapped_glu_kernels(device: torch.device, dtype: torch.dtype, width: int) -> None:
    """Compile the kernel pair, forward and backward, for ``width``-wide halves in ``dtype``: as the two halves of one
    ``[T, 2 * width]`` projection, which upstream's experts chunk, and as two contiguous tensors, since Triton
    specializes a launch on its row strides and pointer alignment. Rank-local."""
    # Two rows: one row is contiguous at any row stride, so ``contiguous`` would keep the chunk's.
    gate_up = torch.zeros(2, 2 * width, device=device, dtype=dtype, requires_grad=True)
    gate, up = gate_up.chunk(2, dim=-1)
    for halves in ((gate, up), (gate.contiguous(), up.contiguous())):
        out = fused_softcapped_silu_mul(*halves, 1.0, 1.0)
        torch.autograd.grad(out, gate_up, torch.ones_like(out))
