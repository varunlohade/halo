"""An output embedding whose row count is off a multiple of 8, run as a GEMM at the aligned width: a bf16 GEMM whose
N or inner dimension is off it falls to an align-2 kernel, 4 to 9 times slower."""

from __future__ import annotations

import logging
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.log import warn_once

logger = logging.getLogger(__name__)

_warned_unaligned: set[str] = set()


def _aligned_rows(rows: int) -> int:
    return -(-rows // 8) * 8


def _is_plain_local(weight: torch.Tensor) -> bool:
    return type(weight) in (torch.Tensor, nn.Parameter) and not weight.is_meta


def _has_aligned_storage(weight: torch.Tensor) -> bool:
    """A plain local weight at the start of a contiguous storage holding exactly its aligned rows."""
    rows, hidden = weight.shape
    return (
        _is_plain_local(weight)
        and weight.is_contiguous()
        and weight.storage_offset() == 0
        and weight.untyped_storage().nbytes() == _aligned_rows(rows) * hidden * weight.element_size()
    )


def _pad_storage(head: nn.Linear) -> None:
    """Moves ``head.weight`` into a zero-tailed storage of its aligned rows, keeping the parameter object."""
    weight = head.weight
    if not _is_plain_local(weight) or _has_aligned_storage(weight):
        return
    rows, hidden = weight.shape
    with torch.no_grad():
        storage = weight.new_zeros(_aligned_rows(rows), hidden)
        storage[:rows].copy_(weight)
    weight.data = storage[:rows]


def _aligned_forward(self: nn.Linear, hidden: torch.Tensor) -> torch.Tensor:
    weight = self.weight
    if not _has_aligned_storage(weight):
        warn_once(
            logger,
            _warned_unaligned,
            type(self).__name__,
            "The output embedding's weight (%s on %s) is not held in an aligned storage: it runs at its own width of "
            "%d rows, on the slower align-2 GEMM kernel.",
            type(weight).__name__,
            weight.device,
            weight.shape[0],
        )
        return F.linear(hidden, weight)
    rows, width = weight.shape
    return F.linear(hidden, weight.as_strided((_aligned_rows(rows), width), (width, 1)))[..., :rows]


def _aligned_apply(self: nn.Linear, fn, recurse: bool = True):
    """``nn.Module._apply`` (``.to``, ``.cuda``, a dtype cast) gives the weight a storage of its own rows; this puts
    it back in an aligned one."""
    result = nn.Module._apply(self, fn, recurse)
    _pad_storage(self)
    return result


def install_aligned_head(linear: nn.Linear) -> None:
    """Idempotent; a no-op on an aligned row count; raises on a head with a bias. The weight's storage holds
    ``round_up(rows, 8)`` rows, the parameter its first ``rows`` and the rest zeros, and the forward multiplies by an
    ``as_strided`` view of the whole storage and keeps the first ``rows`` columns. The parameter keeps its shape,
    values and identity, and a trained one takes its gradient through the view; the zero rows add nothing to the input
    gradient. A weight that is not a plain local tensor (meta, a DTensor shard) is padded at the next ``.to()``, or
    else runs at its own width with a warning."""
    if linear.bias is not None:
        raise ValueError(f"install_aligned_head takes a bias-free output embedding, not {linear}.")
    if linear.out_features == _aligned_rows(linear.out_features):
        return
    _pad_storage(linear)
    linear.forward = types.MethodType(_aligned_forward, linear)
    linear._apply = types.MethodType(_aligned_apply, linear)
