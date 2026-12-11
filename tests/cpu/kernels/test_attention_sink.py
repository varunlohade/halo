#!/usr/bin/env python
"""Inkling 2's attention sink: the closed-form gradient the kernel pair computes term for term is autograd's in fp64,
queries with no key in reach (``lse`` -inf) included, and ``inkling2_relative_flex`` hands the pair every row of its
batch and its tokens alone, in one launch forward and one backward; CUDA states the pair does not take run the eager ops,
and the modules other families import load without Triton. The launches run in torch over the strides the kernels read;
the Triton bodies are `tests/gpu/kernels/test_attention_sink.py`'s."""

import os
import subprocess
import sys
from unittest import mock

import pytest
import torch
from torch.nn.attention import flex_attention as flex_attention_module
from torch.nn.attention.flex_attention import flex_attention

from halo.kernels import attention_sink
from halo.kernels.attention_sink import (
    attention_sink_closed_form,
    fused_attention_sink,
    warm_attention_sink_kernels,
)
from halo.models.attention import inkling2_relative_flex
from halo.models.attention.inkling2_relative_flex import attention_sink_eager
from halo.models.families import inkling2 as inkling2_family
from tests.common.flex_sliding import no_device_check
from tests.common.repo import REPO_ROOT

HEADS, WIDTH = 4, 16
# fp64 on both sides, far below a gradient missing a term (~0.1).
FP64_REL_TOL = 1e-13


def _states(dtype: torch.dtype, batch: int = 2, tokens: int = 7) -> tuple[torch.Tensor, ...]:
    """``attended``, ``lse`` with -inf at the first two tokens of the last row, whose ``attended`` is then zero,
    ``sinks`` and a gradient of the output."""
    generator = torch.Generator().manual_seed(0)

    def draw(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator, dtype=torch.float64)

    attended = draw(batch, HEADS, tokens, WIDTH)
    lse = draw(batch, HEADS, tokens) * 4
    attended[-1, :, :2] = 0
    lse[-1, :, :2] = -torch.inf
    sinks, grad = draw(batch, HEADS, tokens, 1) * 2, draw(batch, tokens, HEADS, WIDTH)
    return attended.to(dtype), lse.to(dtype), sinks.to(dtype), grad.to(dtype)


def _rel(actual: torch.Tensor, reference: torch.Tensor) -> float:
    return ((actual - reference).abs().max() / reference.abs().max()).item()


def test_closed_form_gradient_is_autograds():
    *states, grad = _states(torch.float64)
    attended, lse, sinks = leaves = [t.clone().requires_grad_() for t in states]
    (attended * torch.sigmoid(lse - sinks.squeeze(-1)).unsqueeze(-1)).transpose(1, 2).backward(grad)
    closed = attention_sink_closed_form(*states, grad)
    for actual, leaf in zip(closed, leaves, strict=True):
        assert actual.shape == leaf.shape
        assert _rel(actual, leaf.grad) < FP64_REL_TOL
        assert torch.isfinite(actual).all()
        assert (actual[-1, :, :2] == 0).all(), "a query with no key in reach gives no gradient"
    # The check sees each term: no sigmoid slope, or the share's complement, misses by far more than the tolerance.
    share = torch.sigmoid(states[1] - states[2].squeeze(-1))
    assert _rel((grad.transpose(1, 2) * states[0]).sum(-1), lse.grad) > 1e-2
    assert _rel(grad.transpose(1, 2) * (1 - share).unsqueeze(-1), attended.grad) > 1e-2


class _Launch:
    """A ``kernel[grid](...)`` launch run in torch over the strides its program reads; ``grids`` keeps each grid."""

    def __init__(self, run):
        self.run, self.grids = run, []

    def __getitem__(self, grid):
        self.grids.append(grid)
        return self.run


def _read(attended, lse, sinks, strides, batch, heads, tokens, width):
    return (
        attended.as_strided((batch, heads, tokens, width), (*strides[:3], 1)),
        lse.as_strided((batch, heads, tokens), strides[3:6]),
        sinks.as_strided((batch, heads, tokens, 1), (*strides[6:], 1)),
    )


def _fwd(attended, lse, sinks, out, tokens, heads, width, *strides, **options):
    assert out.is_contiguous() and options["BLOCK_D"] >= width
    out.copy_(attention_sink_eager(*_read(attended, lse, sinks, strides, out.shape[0], heads, tokens, width)))


def _bwd(attended, lse, sinks, dout, dx, dlse, dsinks, tokens, heads, width, *strides, **options):
    assert dout.is_contiguous()
    states = _read(attended, lse, sinks, strides, dout.shape[0], heads, tokens, width)
    grads = attention_sink_closed_form(*(t.float() for t in states), dout.float())
    for out, grad in zip((dx, dlse, dsinks), grads, strict=True):
        if out is not None:
            assert out.is_contiguous()
            out.copy_(grad)


@pytest.fixture
def launches(monkeypatch):
    forward, backward = _Launch(_fwd), _Launch(_bwd)
    monkeypatch.setattr(attention_sink, "_sink_fwd_kernel", forward)
    monkeypatch.setattr(attention_sink, "_sink_bwd_kernel", backward)
    return forward, backward


def _flex_outputs_and_gradients(batch: int, tokens: int, frozen: tuple[str, ...]):
    """One bf16 ``inkling2_relative_flex`` call on the transposed views a layer hands over, the last row's first seven
    tokens padding, with the leaves named in ``frozen`` taking no gradient."""
    generator = torch.Generator().manual_seed(tokens)
    shapes = {
        "query": (batch, tokens, HEADS, WIDTH),
        "key": (batch, tokens, 2, WIDTH),
        "value": (batch, tokens, 2, WIDTH),
        "bias": (batch, HEADS, tokens, 32),
        "sinks": (batch, tokens, HEADS),
    }
    leaves = {
        name: torch.randn(shape, generator=generator).bfloat16().requires_grad_(name not in frozen)
        for name, shape in shapes.items()
    }
    attention_mask = torch.ones(batch, tokens, dtype=torch.long)
    attention_mask[-1, :7] = 0
    with (
        mock.patch.object(flex_attention_module, "_validate_device", no_device_check),
        mock.patch.object(inkling2_relative_flex, "_compiled_flex", flex_attention),
    ):
        out, _ = inkling2_relative_flex.inkling2_relative_flex_attention(
            None,
            *(leaves[name].transpose(1, 2) for name in ("query", "key", "value")),
            attention_mask,
            0.25,
            position_bias=leaves["bias"],
            sinks=leaves["sinks"].transpose(1, 2).unsqueeze(-1),
        )
        out.backward(torch.randn(out.shape, generator=generator).to(out.dtype))
    return {"output": out.detach(), **{name: leaf.grad for name, leaf in leaves.items()}}


@pytest.mark.parametrize("tokens", [48, 150], ids=["padded past one tile", "past one tile"])
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize(
    "frozen",
    [(), ("sinks",), ("query", "key", "value", "bias")],
    ids=["all train", "frozen sinks", "sinks alone"],
)
def test_the_attention_takes_the_pair_once_each_way_and_matches_the_eager_tail(
    launches, monkeypatch, batch, tokens, frozen
):
    eager = _flex_outputs_and_gradients(batch, tokens, frozen)
    assert launches[0].grids == [], "premise: a CPU call runs the eager ops"
    inkling2_family.apply_inkling2_patches()
    monkeypatch.setattr(inkling2_relative_flex, "_apply_sinks", inkling2_family._cuda_sink_forward)
    fused = _flex_outputs_and_gradients(batch, tokens, frozen)
    grid = (-(-tokens // attention_sink._BLOCK_T), HEADS, batch)
    assert [launch.grids for launch in launches] == [[grid], [grid]]
    assert fused["output"].is_contiguous() and fused["output"].shape == (batch, tokens, HEADS, WIDTH)
    for name, expected in eager.items():
        if expected is None:
            assert name in frozen and fused[name] is None, name
            continue
        assert torch.isfinite(fused[name]).all(), name
        assert fused[name].dtype == expected.dtype and torch.equal(fused[name], expected), name


def test_the_warmup_compiles_every_set_of_gradients_a_backward_writes(launches, monkeypatch):
    written = []

    def recording(*arguments, **options):
        written.append(tuple(grad is not None for grad in arguments[4:7]))
        _bwd(*arguments, **options)

    monkeypatch.setattr(launches[1], "run", recording)
    warm_attention_sink_kernels(torch.device("cpu"), torch.bfloat16, torch.bfloat16, HEADS, WIDTH)
    assert written == [(True, True, True), (True, True, False), (False, False, True)]


def test_no_tokens_launch_nothing(launches):
    attended, lse, sinks, _ = _states(torch.float32, tokens=0)
    out = fused_attention_sink(attended.requires_grad_(), lse, sinks)
    out.sum().backward()
    assert out.shape == (2, 0, HEADS, WIDTH) and attended.grad.shape == attended.shape
    assert launches[0].grids == launches[1].grids == []


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda attended, lse, sinks: (attended, lse[..., :-1], sinks), "one value per head and token"),
        (lambda attended, lse, sinks: (attended, lse, sinks.squeeze(-1)), "one value per head and token"),
        (lambda attended, lse, sinks: (attended, lse.bfloat16(), sinks), "fp32 normalizers"),
        (lambda attended, lse, sinks: (attended[..., ::2], lse, sinks), "unit-stride head vectors"),
    ],
    ids=["lse", "sinks", "lse dtype", "strided head vectors"],
)
def test_an_unsupported_layout_raises(change, message):
    attended, lse, sinks, _ = _states(torch.float32)
    with pytest.raises(ValueError, match=message):
        fused_attention_sink(*change(attended, lse, sinks))


def _cuda_states(dtype: torch.dtype = torch.bfloat16) -> mock.Mock:
    return mock.Mock(is_cuda=True, dtype=dtype, device=torch.device("cuda"))


def test_cuda_states_take_the_forward_the_family_patch_installs_and_refuse_none(monkeypatch):
    """No silent fallback: with no forward installed a CUDA call raises, and a CPU call never reads the installed."""
    attended, lse, sinks, _ = _states(torch.float32)
    monkeypatch.setattr(inkling2_relative_flex, "_cuda_sink_forward", None)
    with pytest.raises(RuntimeError, match="apply_inkling2_patches"):
        inkling2_relative_flex._apply_sinks(_cuda_states(), lse, sinks)
    eager = attention_sink_eager(attended, lse, sinks)
    assert torch.equal(inkling2_relative_flex._apply_sinks(attended, lse, sinks), eager)

    inkling2_family.apply_inkling2_patches()
    assert inkling2_relative_flex._cuda_sink_forward is inkling2_family._cuda_sink_forward
    monkeypatch.setattr(inkling2_family, "fused_attention_sink", lambda *states: "fused")
    assert inkling2_relative_flex._apply_sinks(_cuda_states(), lse, sinks) == "fused"
    assert torch.equal(inkling2_relative_flex._apply_sinks(attended, lse, sinks), eager)


@pytest.mark.parametrize("eager_case", ["fp32", "autocast", "knob off"])
def test_cuda_states_the_pair_does_not_take_run_the_eager_ops(monkeypatch, eager_case):
    inkling2_family.apply_inkling2_patches()
    monkeypatch.setattr(inkling2_family, "fused_attention_sink", lambda *states: "fused")
    monkeypatch.setattr(inkling2_family, "attention_sink_eager", lambda *states: "eager")
    assert inkling2_relative_flex._apply_sinks(_cuda_states(), None, None) == "fused", "premise"
    if eager_case == "autocast":
        monkeypatch.setattr(torch, "is_autocast_enabled", lambda device_type: device_type == "cuda")
    if eager_case == "knob off":
        monkeypatch.setattr(inkling2_family, "fused_attention_sink_enabled", lambda: False)
    states = _cuda_states(torch.float32 if eager_case == "fp32" else torch.bfloat16)
    assert inkling2_relative_flex._apply_sinks(states, None, None) == "eager"


# What a family other than Inkling 2, or a host that launches no kernel, imports.
_TRITON_FREE_MODULES = (
    "halo.models.attention.selection",
    "halo.models.moe.family_specs",
    "halo.configs.parallelism_arguments",
    "halo.data.collators.factory",
    "halo.checkpoint.config_export",
)


def _import_without_triton(*modules: str) -> subprocess.CompletedProcess:
    script = "import importlib, sys; sys.modules['triton'] = None; [importlib.import_module(m) for m in sys.argv[1:]]"
    return subprocess.run(
        [sys.executable, "-c", script, *modules],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        # Pinned to this tree: the images bake a repo copy on PYTHONPATH.
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
        timeout=300,
    )


def test_modules_every_family_imports_load_without_triton():
    blocked = _import_without_triton("halo.kernels.attention_sink")
    assert blocked.returncode != 0 and "triton" in blocked.stderr, "premise: the subprocess blocks triton"
    imported = _import_without_triton(*_TRITON_FREE_MODULES)
    assert imported.returncode == 0, imported.stderr[-2000:]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
