"""The row layout and launch tiles of the elementwise Triton kernel pairs that read ``[..., W]`` tensors row by row: one
program covers ``ROWS`` rows of a ``BLOCK_M``-column tile. Also the sigmoid the fused gates share."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import exp


def as_rows(t: torch.Tensor) -> torch.Tensor:
    """A ``[..., W]`` tensor as ``[R, W]`` rows with unit column stride. Evenly spaced rows, as a ``chunk`` half or one
    slot of a stacked tensor, keep their row stride; strided columns are copied."""
    if t.stride(-1) != 1:
        t = t.contiguous()
    return t.reshape(-1, t.shape[-1])


def resolve_row_launch(n_rows: int, width: int) -> tuple[tuple[int, int], dict]:
    """The grid and the ``BLOCK_M``/``ROWS`` tile for ``n_rows`` rows of ``width`` columns, keyed on the width alone so
    one binary serves every row count."""
    block_m, rows = (1024, 4) if width <= 1024 else (512, 8)
    return (triton.cdiv(n_rows, rows), triton.cdiv(width, block_m)), {"BLOCK_M": block_m, "ROWS": rows}


@triton.jit
def torch_sigmoid(logits):
    # libdevice's exp and a correctly rounded division, as torch computes it; ``tl.sigmoid`` approximates both.
    return tl.div_rn(1.0, 1.0 + exp(-logits))
