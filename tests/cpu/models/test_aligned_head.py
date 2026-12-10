#!/usr/bin/env python
"""The aligned output embedding: the parameter keeps its shape, values and identity over an aligned zero-tailed storage,
the forward multiplies at the aligned width and gives the same logits and gradients, a move or cast re-aligns it, and
Inkling 2's load installs it on its head."""

import copy
import logging

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.model_loading.finalization import finalize_loaded_model
from halo.models import aligned_head, kernel_warmups
from halo.models.aligned_head import install_aligned_head
from halo.models.families import inkling2 as inkling2_family
from tests.common.inkling2 import TINY_INKLING2_TEXT
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

HIDDEN, ROWS, ALIGNED, TOKENS = 64, 500, 504, 37


def _head(dtype=torch.float32) -> nn.Linear:
    torch.manual_seed(0)
    return nn.Linear(HIDDEN, ROWS, bias=False).to(dtype)


@pytest.fixture
def gemm_widths(monkeypatch):
    widths = []
    linear = F.linear

    def spy(input, weight, bias=None):
        widths.append(weight.shape[0])
        return linear(input, weight, bias)

    monkeypatch.setattr(F, "linear", spy)
    return widths


def test_the_parameter_keeps_its_shape_values_and_identity_over_an_aligned_zero_tail():
    head = _head()
    parameter, before = head.weight, head.weight.detach().clone()
    install_aligned_head(head)
    assert head.weight is parameter
    assert head.weight.shape == (ROWS, HIDDEN) and torch.equal(head.weight, before)
    assert head.state_dict()["weight"].shape == (ROWS, HIDDEN)
    storage = head.weight.as_strided((ALIGNED, HIDDEN), (HIDDEN, 1))
    assert head.weight.untyped_storage().nbytes() == ALIGNED * HIDDEN * 4
    assert storage.data_ptr() == head.weight.data_ptr()
    assert not storage[ROWS:].any()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("trained", [False, True], ids=["frozen", "trained"])
def test_logits_and_gradients_match_the_plain_head_at_the_aligned_width(gemm_widths, dtype, trained):
    reference = _head(dtype).requires_grad_(trained)
    head = copy.deepcopy(reference)
    install_aligned_head(head)
    hidden = torch.randn(2, TOKENS, HIDDEN, dtype=dtype, requires_grad=True)
    hidden_ref = hidden.detach().clone().requires_grad_()
    grad = torch.randn(2, TOKENS, ROWS, dtype=dtype)

    gemm_widths.clear()
    logits = head(hidden)
    assert gemm_widths == [ALIGNED]
    logits_ref = reference(hidden_ref)
    assert logits.shape == logits_ref.shape and torch.equal(logits, logits_ref)
    logits.backward(grad)
    logits_ref.backward(grad)
    assert torch.equal(hidden.grad, hidden_ref.grad)
    if trained:
        assert head.weight.grad.shape == (ROWS, HIDDEN) and torch.equal(head.weight.grad, reference.weight.grad)
    else:
        assert head.weight.grad is None
    assert not head.weight.as_strided((ALIGNED, HIDDEN), (HIDDEN, 1))[ROWS:].any()


def test_a_move_or_cast_realigns_the_storage(gemm_widths):
    head = _head()
    install_aligned_head(head)
    parameter, values = head.weight, head.weight.detach().to(torch.bfloat16)
    head.to(torch.bfloat16)
    assert head.weight is parameter and torch.equal(head.weight, values)
    assert head.weight.untyped_storage().nbytes() == ALIGNED * HIDDEN * 2
    head(torch.randn(TOKENS, HIDDEN, dtype=torch.bfloat16))
    assert gemm_widths == [ALIGNED]


def test_a_weight_out_of_its_aligned_storage_runs_at_its_own_width_and_warns(gemm_widths, caplog, monkeypatch):
    monkeypatch.setattr(aligned_head, "_warned_unaligned", set())
    head = _head()
    install_aligned_head(head)
    head.weight.data = head.weight.detach().clone()
    hidden = torch.randn(TOKENS, HIDDEN)
    with caplog.at_level(logging.WARNING, logger=aligned_head.__name__):
        logits = head(hidden)
    assert gemm_widths == [ROWS] and torch.equal(logits, hidden @ head.weight.T)
    assert "not held in an aligned storage" in caplog.text


def test_an_aligned_head_is_left_alone_and_a_biased_one_refused():
    head = nn.Linear(HIDDEN, ALIGNED, bias=False)
    install_aligned_head(head)
    assert "forward" not in vars(head) and head.weight.untyped_storage().nbytes() == ALIGNED * HIDDEN * 4
    with pytest.raises(ValueError, match="bias-free"):
        install_aligned_head(nn.Linear(HIDDEN, ROWS))


@pytest.fixture
def registered(monkeypatch):
    monkeypatch.setattr(kernel_warmups, "_warmups", [])
    inkling2_family.apply_inkling2_patches()


@pytest.mark.parametrize("family", ["inkling2_text", "inkling2_loop_text"])
def test_loading_inkling2_aligns_its_head_and_keeps_its_logits(registered, gemm_widths, family):
    rows = TINY_INKLING2_TEXT["unpadded_vocab_size"]
    model = tiny_family_model(TINY_MOE_FAMILIES[family], overrides={"vocab_size": rows}).eval()
    reference = copy.deepcopy(model)
    finalize_loaded_model(model)
    assert rows % 8 and model.lm_head.weight.shape == (rows, TINY_INKLING2_TEXT["hidden_size"])
    input_ids = torch.randint(0, rows, (1, 16))
    gemm_widths.clear()
    logits = model(input_ids=input_ids).logits
    head_widths = [width for width in gemm_widths if width >= rows]
    assert head_widths == [rows + 8 - rows % 8]
    assert torch.equal(logits, reference(input_ids=input_ids).logits)


def test_loading_another_family_leaves_its_head_alone(registered):
    model = nn.Sequential(nn.Linear(HIDDEN, ROWS, bias=False))
    finalize_loaded_model(model)
    assert "forward" not in vars(model[0])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
