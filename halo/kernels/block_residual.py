"""Inkling 2's block and message attention residuals as one Triton kernel pair, CUDA only. One program per position
reads the states where they lie and keeps only an fp32 norm scale and logit per state, with no stacked fp32 copy; the
backward recomputes the normalized states, and every row reduction stays in its program, so a run is repeatable.
``HALO_FUSED_BLOCK_RESIDUAL=0`` runs the eager form on CUDA too."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag

_FUSED_BLOCK_RESIDUAL_ENABLED = env_flag("HALO_FUSED_BLOCK_RESIDUAL", True)
# Columns one program holds per pass, a power of two as ``tl.arange`` takes; the hidden size is a runtime argument, so
# one compile per dtype pair and query count serves every width and row count.
_CHUNK = 1024
_WARPS = 4
# Triton specializes an int argument on divisibility by 16, and some releases on 1. Inkling 2 stacks at most eight
# blocks, so these cover every class a step selects; an empty stack also passes the partial state's pointer as the
# blocks'.
_WARMUP_BLOCK_COUNTS = (0, 1, 2)


def fused_block_residual_enabled() -> bool:
    return _FUSED_BLOCK_RESIDUAL_ENABLED


def block_residual_eager(
    blocks: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor, eps: float
) -> torch.Tensor:
    """Upstream's maths: ``[..., N, H]`` block states, the ``[..., H]`` partial one and ``[Q, H]`` queries to the
    ``[..., Q, H]`` fp32 mix, the states stacked, normalized without a weight and attended over."""
    stacked = torch.cat([blocks, partial.unsqueeze(-2)], dim=-2).float()
    normed = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + eps)
    weights = (normed @ queries.float().T * stacked.shape[-1] ** -0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ normed


def block_residual_closed_form(
    blocks: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor, eps: float, grad_out: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The kernel pair's gradient in torch, term for term, for the CPU tests: ``(d_blocks, d_partial, d_queries)``.

    With ``n_j = x_j * r_j``, ``s_qj = c * n_j . q_q``, ``w = softmax_j(s)`` and ``o_q = sum_j w_qj n_j``:
    ``ds_qj = w_qj (do_q . n_j - do_q . o_q)``, ``dn_j = sum_q w_qj do_q + c ds_qj q_q``, and the norm's
    ``dx_j = r_j (dn_j - n_j (n_j . dn_j) / H)``, where ``n_j . dn_j = sum_q w_qj (do_q . n_j) + ds_qj s_qj`` needs no
    second pass over the columns."""
    stacked = torch.cat([blocks, partial.unsqueeze(-2)], dim=-2).float()
    hidden = stacked.shape[-1]
    scale = hidden**-0.5
    rstd = torch.rsqrt(stacked.square().mean(-1, keepdim=True) + eps)
    normed = stacked * rstd
    q = queries.float()
    logits = normed @ q.T * scale  # [..., J, Q]
    weights = logits.softmax(dim=-2)
    out = weights.transpose(-1, -2) @ normed  # [..., Q, H]
    do = grad_out.float()
    delta = (do * out).sum(-1)  # [..., Q]
    dots = normed @ do.transpose(-1, -2)  # [..., J, Q]: do_q . n_j
    dlogits = weights * (dots - delta.unsqueeze(-2))
    n_dot_dn = (weights * dots + dlogits * logits).sum(-1, keepdim=True)  # [..., J, 1]
    dnormed = weights @ do + scale * dlogits @ q  # [..., J, H]
    dstacked = rstd * (dnormed - normed * n_dot_dn / hidden)
    dq = scale * torch.einsum("...jq,...jh->qh", dlogits, normed)
    return dstacked[..., :-1, :].to(blocks.dtype), dstacked[..., -1, :].to(partial.dtype), dq.to(queries.dtype)


@triton.jit
def _load_state(blocks_ptr, partial_ptr, row, j, n_blocks, cols, mask, stride_br, stride_bn, stride_pr):
    if j < n_blocks:
        x = tl.load(blocks_ptr + row * stride_br + j * stride_bn + cols, mask=mask, other=0.0).to(tl.float32)
    else:
        x = tl.load(partial_ptr + row * stride_pr + cols, mask=mask, other=0.0).to(tl.float32)
    return x


@triton.jit
def _fwd_kernel(
    blocks_ptr,
    partial_ptr,
    q_ptr,
    out_ptr,
    rstd_ptr,
    logits_ptr,
    lse_ptr,
    n_blocks,
    hidden,
    eps,
    scale,
    stride_br,
    stride_bn,
    stride_pr,
    Q: tl.constexpr,
    Q_PAD: tl.constexpr,
    CHUNK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    n_states = n_blocks + 1
    qs = tl.arange(0, Q_PAD)
    qmask = qs < Q
    lanes = tl.arange(0, CHUNK)
    m = tl.full([Q_PAD], float("-inf"), tl.float32)
    total = tl.zeros([Q_PAD], tl.float32)
    # Pass 1: each state's norm scale and logits, with the softmax's running max and sum over the states.
    for j in range(0, n_states):
        squares = tl.zeros([CHUNK], tl.float32)
        dots = tl.zeros([Q_PAD, CHUNK], tl.float32)
        for start in range(0, hidden, CHUNK):
            cols = start + lanes
            cmask = cols < hidden
            x = _load_state(blocks_ptr, partial_ptr, row, j, n_blocks, cols, cmask, stride_br, stride_bn, stride_pr)
            qt = tl.load(q_ptr + qs[:, None] * hidden + cols[None, :], mask=qmask[:, None] & cmask[None, :], other=0.0)
            squares += x * x
            dots += qt * x[None, :]
        r = tl.math.rsqrt(tl.sum(squares, 0) / hidden + eps)
        s = tl.sum(dots, 1) * r * scale
        tl.store(rstd_ptr + row * n_states + j, r)
        tl.store(logits_ptr + (row * n_states + j) * Q + qs, s, mask=qmask)
        m_new = tl.maximum(m, s)
        total = total * tl.exp(m - m_new) + tl.exp(s - m_new)
        m = m_new
    lse = m + tl.log(total)
    tl.store(lse_ptr + row * Q + qs, lse, mask=qmask)
    # Pass 2: the weighted sum of the normalized states, a column chunk at a time.
    for start in range(0, hidden, CHUNK):
        cols = start + lanes
        cmask = cols < hidden
        acc = tl.zeros([Q_PAD, CHUNK], tl.float32)
        for j in range(0, n_states):
            x = _load_state(blocks_ptr, partial_ptr, row, j, n_blocks, cols, cmask, stride_br, stride_bn, stride_pr)
            r = tl.load(rstd_ptr + row * n_states + j)
            s = tl.load(logits_ptr + (row * n_states + j) * Q + qs, mask=qmask, other=0.0)
            w = tl.where(qmask, tl.exp(s - lse), 0.0)
            acc += w[:, None] * (x * r)[None, :]
        tl.store(
            out_ptr + row * Q * hidden + qs[:, None] * hidden + cols[None, :],
            acc,
            mask=qmask[:, None] & cmask[None, :],
        )


@triton.jit
def _bwd_kernel(
    blocks_ptr,
    partial_ptr,
    q_ptr,
    out_ptr,
    dout_ptr,
    rstd_ptr,
    logits_ptr,
    lse_ptr,
    dlogits_ptr,
    ndn_ptr,
    dblocks_ptr,
    dpartial_ptr,
    n_blocks,
    hidden,
    scale,
    stride_br,
    stride_bn,
    stride_pr,
    stride_dbr,
    stride_dbn,
    stride_dpr,
    Q: tl.constexpr,
    Q_PAD: tl.constexpr,
    CHUNK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    n_states = n_blocks + 1
    qs = tl.arange(0, Q_PAD)
    qmask = qs < Q
    lanes = tl.arange(0, CHUNK)
    row_q = row * Q * hidden + qs[:, None] * hidden
    lse = tl.load(lse_ptr + row * Q + qs, mask=qmask, other=0.0)
    # Each query's output gradient against its output, the softmax backward's shift.
    delta_acc = tl.zeros([Q_PAD, CHUNK], tl.float32)
    for start in range(0, hidden, CHUNK):
        cols = start + lanes
        tmask = qmask[:, None] & (cols < hidden)[None, :]
        do = tl.load(dout_ptr + row_q + cols[None, :], mask=tmask, other=0.0)
        o = tl.load(out_ptr + row_q + cols[None, :], mask=tmask, other=0.0)
        delta_acc += do * o
    delta = tl.sum(delta_acc, 1)
    # Pass 1: per state, the logits' gradient and n . dn, from do_q . n_j alone.
    for j in range(0, n_states):
        r = tl.load(rstd_ptr + row * n_states + j)
        dots_acc = tl.zeros([Q_PAD, CHUNK], tl.float32)
        for start in range(0, hidden, CHUNK):
            cols = start + lanes
            cmask = cols < hidden
            x = _load_state(blocks_ptr, partial_ptr, row, j, n_blocks, cols, cmask, stride_br, stride_bn, stride_pr)
            do = tl.load(dout_ptr + row_q + cols[None, :], mask=qmask[:, None] & cmask[None, :], other=0.0)
            dots_acc += do * x[None, :]
        dots = tl.sum(dots_acc, 1) * r
        s = tl.load(logits_ptr + (row * n_states + j) * Q + qs, mask=qmask, other=0.0)
        w = tl.where(qmask, tl.exp(s - lse), 0.0)
        ds = w * (dots - delta)
        tl.store(dlogits_ptr + (row * n_states + j) * Q + qs, ds, mask=qmask)
        tl.store(ndn_ptr + row * n_states + j, tl.sum(w * dots + ds * s, 0))
    # Pass 2: each state's gradient through the mix, the logits and its norm.
    for j in range(0, n_states):
        r = tl.load(rstd_ptr + row * n_states + j)
        ndn = tl.load(ndn_ptr + row * n_states + j)
        s = tl.load(logits_ptr + (row * n_states + j) * Q + qs, mask=qmask, other=0.0)
        w = tl.where(qmask, tl.exp(s - lse), 0.0)
        ds = tl.load(dlogits_ptr + (row * n_states + j) * Q + qs, mask=qmask, other=0.0)
        for start in range(0, hidden, CHUNK):
            cols = start + lanes
            cmask = cols < hidden
            tmask = qmask[:, None] & cmask[None, :]
            x = _load_state(blocks_ptr, partial_ptr, row, j, n_blocks, cols, cmask, stride_br, stride_bn, stride_pr)
            do = tl.load(dout_ptr + row_q + cols[None, :], mask=tmask, other=0.0)
            qt = tl.load(q_ptr + qs[:, None] * hidden + cols[None, :], mask=tmask, other=0.0)
            dn = tl.sum(w[:, None] * do + scale * ds[:, None] * qt, 0)
            dx = r * (dn - x * r * ndn / hidden)
            # Each branch stores through its own pointer: the blocks and the partial state may differ in dtype.
            if j < n_blocks:
                tl.store(
                    dblocks_ptr + row * stride_dbr + j * stride_dbn + cols,
                    dx.to(dblocks_ptr.dtype.element_ty),
                    mask=cmask,
                )
            else:
                tl.store(dpartial_ptr + row * stride_dpr + cols, dx.to(dpartial_ptr.dtype.element_ty), mask=cmask)


def _rows(blocks: torch.Tensor, partial: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``[R, N, H]`` and ``[R, H]`` views with unit column stride, copied only when the columns are strided."""
    hidden = partial.shape[-1]
    partial2d = partial.reshape(-1, hidden)
    # The row count comes from the partial state: with no block yet, ``-1`` cannot be inferred from an empty tensor.
    blocks3d = blocks.reshape(partial2d.shape[0], blocks.shape[-2], hidden)
    if blocks3d.stride(-1) != 1:
        blocks3d = blocks3d.contiguous()
    if partial2d.stride(-1) != 1:
        partial2d = partial2d.contiguous()
    return blocks3d, partial2d


class _FusedBlockResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, blocks: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor, eps: float) -> torch.Tensor:
        blocks3d, partial2d = _rows(blocks, partial)
        q = queries.float().contiguous()
        rows, n_blocks, hidden = partial2d.shape[0], blocks3d.shape[1], partial2d.shape[1]
        n_queries = q.shape[0]
        device = partial.device
        out = torch.empty(rows, n_queries, hidden, device=device, dtype=torch.float32)
        rstd = torch.empty(rows, n_blocks + 1, device=device, dtype=torch.float32)
        logits = torch.empty(rows, n_blocks + 1, n_queries, device=device, dtype=torch.float32)
        lse = torch.empty(rows, n_queries, device=device, dtype=torch.float32)
        # With no block yet the blocks tensor is empty: the kernel never reads it, so it takes the partial's pointer.
        blocks_arg = blocks3d if n_blocks else partial2d
        if rows:
            _fwd_kernel[(rows,)](
                blocks_arg,
                partial2d,
                q,
                out,
                rstd,
                logits,
                lse,
                n_blocks,
                hidden,
                eps,
                hidden**-0.5,
                blocks3d.stride(0),
                blocks3d.stride(1),
                partial2d.stride(0),
                Q=n_queries,
                Q_PAD=triton.next_power_of_2(n_queries),
                CHUNK=_CHUNK,
                num_warps=_WARPS,
            )
        ctx.save_for_backward(blocks3d, partial2d, q, out, rstd, logits, lse)
        ctx.shapes = (blocks.shape, partial.shape, queries.dtype)
        return out.view(*partial.shape[:-1], n_queries, hidden)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        blocks3d, partial2d, q, out, rstd, logits, lse = ctx.saved_tensors
        blocks_shape, partial_shape, query_dtype = ctx.shapes
        rows, n_blocks, hidden = partial2d.shape[0], blocks3d.shape[1], partial2d.shape[1]
        n_queries = q.shape[0]
        dout = grad_out.reshape(rows, n_queries, hidden).float().contiguous()
        dblocks = torch.empty(blocks3d.shape, device=blocks3d.device, dtype=blocks3d.dtype)
        dpartial = torch.empty(partial2d.shape, device=partial2d.device, dtype=partial2d.dtype)
        dlogits = torch.empty_like(logits)
        ndn = torch.empty_like(rstd)
        if rows:
            _bwd_kernel[(rows,)](
                blocks3d if n_blocks else partial2d,
                partial2d,
                q,
                out,
                dout,
                rstd,
                logits,
                lse,
                dlogits,
                ndn,
                dblocks if n_blocks else dpartial,
                dpartial,
                n_blocks,
                hidden,
                hidden**-0.5,
                blocks3d.stride(0),
                blocks3d.stride(1),
                partial2d.stride(0),
                dblocks.stride(0),
                dblocks.stride(1),
                dpartial.stride(0),
                Q=n_queries,
                Q_PAD=triton.next_power_of_2(n_queries),
                CHUNK=_CHUNK,
                num_warps=_WARPS,
            )
        dq = None
        if ctx.needs_input_grad[2]:
            # Only a run that trains the queries (LoRA freezes them) pays for the normalized states here.
            normed = torch.cat([blocks3d, partial2d.unsqueeze(1)], dim=1).float() * rstd.unsqueeze(-1)
            dq = (hidden**-0.5 * torch.einsum("rjq,rjh->qh", dlogits, normed)).to(query_dtype)
        return dblocks.view(blocks_shape), dpartial.view(partial_shape), dq, None


def fused_block_residual(
    blocks: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor, eps: float
) -> torch.Tensor:
    """:func:`block_residual_eager` on the kernel pair: ``[..., N, H]``, ``[..., H]`` and ``[Q, H]`` to the fp32
    ``[..., Q, H]`` mix."""
    return _FusedBlockResidual.apply(blocks, partial, queries, eps)


def warm_block_residual_kernels(
    device: torch.device,
    blocks_dtype: torch.dtype,
    partial_dtype: torch.dtype,
    n_queries: int,
    hidden: int,
    eps: float,
) -> None:
    """Compile the kernel pair, forward and backward, for one dtype pair and query count at each block count in
    :data:`_WARMUP_BLOCK_COUNTS`. Rank-local."""
    queries = torch.zeros(n_queries, hidden, device=device)
    for n_blocks in _WARMUP_BLOCK_COUNTS:
        blocks = torch.zeros(1, n_blocks, hidden, device=device, dtype=blocks_dtype, requires_grad=True)
        partial = torch.zeros(1, hidden, device=device, dtype=partial_dtype, requires_grad=True)
        out = fused_block_residual(blocks, partial, queries, eps)
        torch.autograd.grad(out, (blocks, partial), torch.ones_like(out))
