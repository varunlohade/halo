"""Torch's fused RMSNorm computes each family's eager norm under that family's casting mode, agreeing to bf16 rounding.
A patched module must survive ``torch.save``/``torch.load``; a fused-loss head must refuse to load."""

import functools
import importlib
import io
from types import SimpleNamespace

import pytest
import torch
from liger_kernel.transformers import LigerRMSNorm
from transformers import LagunaConfig, LagunaForCausalLM, Qwen3_5MoeTextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm
from transformers.models.glm4_moe_lite.modeling_glm4_moe_lite import Glm4MoeLiteRMSNorm
from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextRMSNormGated
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssRMSNorm
from transformers.models.laguna.modeling_laguna import LagunaRMSNorm
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeMLP
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeRMSNorm

from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import (
    _fused_glu_forward,
    _native_rms_norm_class,
    apply_fused_modules,
    apply_fused_modules_to_model,
    fused_gated_rms_norm_forward,
    native_rms_norm_forward,
)
from tests.common.liger_appliers import build_rms_norm
from tests.common.models import TINY_LAGUNA_CONFIG, TINY_QWEN35_MOE_CONFIG

NativeNorm = _native_rms_norm_class(Gemma4RMSNorm, casting_mode="gemma")

NATIVE_SPECS = [spec for spec in LIGER_FAMILY_SPECS if spec.rms_norm_kernel == "native"]
# Every weightless class a native spec names, Inkling 2's and Inkling-2-Mini's `UnweightedRMSNorm` among them.
WEIGHTLESS_NORMS = [
    (spec, name)
    for spec in NATIVE_SPECS
    for name in spec.rms_norm
    if not list(build_rms_norm(getattr(importlib.import_module(spec.modeling_module), name), 96, 1e-6).parameters())
]


@pytest.mark.parametrize("with_scale", [True, False])
@pytest.mark.parametrize(
    ("act_dtype", "weight_dtype"),
    [(torch.bfloat16, torch.bfloat16), (torch.float32, torch.float32), (torch.bfloat16, torch.float32)],
)
def test_native_norm_matches_eager(with_scale, act_dtype, weight_dtype):
    torch.manual_seed(0)
    eager = Gemma4RMSNorm(96, eps=1e-6, with_scale=with_scale).to(weight_dtype)
    native = NativeNorm(96, eps=1e-6, with_scale=with_scale).to(weight_dtype)
    if with_scale:
        with torch.no_grad():
            eager.weight.normal_(1.0, 0.1)
            native.weight.copy_(eager.weight)
    x = (torch.randn(5, 7, 96) * 3).to(act_dtype)
    x_eager, x_native = x.clone().requires_grad_(), x.clone().requires_grad_()
    grad = torch.randn(5, 7, 96).to(act_dtype)
    out_eager, out_native = eager(x_eager), native(x_native)
    out_eager.backward(grad)
    out_native.backward(grad)
    assert out_native.dtype == out_eager.dtype == act_dtype
    tol = {"rtol": 1e-5, "atol": 1e-5} if act_dtype == torch.float32 else {"rtol": 2e-2, "atol": 2e-2}
    torch.testing.assert_close(out_native, out_eager, **tol)
    torch.testing.assert_close(x_native.grad, x_eager.grad, **tol)
    if with_scale:
        torch.testing.assert_close(native.weight.grad, eager.weight.grad, **tol)


def _compare(eager, native, act_dtype):
    with torch.no_grad():
        eager.weight.normal_(1.0, 0.1)
        native.weight.copy_(eager.weight)
    x = (torch.randn(5, 7, 96) * 3).to(act_dtype)
    x_eager, x_native = x.clone().requires_grad_(), x.clone().requires_grad_()
    grad = torch.randn(5, 7, 96).to(act_dtype)
    out_eager, out_native = eager(x_eager), native(x_native)
    out_eager.backward(grad.to(out_eager.dtype))
    out_native.backward(grad.to(out_native.dtype))
    assert out_native.dtype == out_eager.dtype
    tol = {"rtol": 1e-5, "atol": 1e-5} if out_eager.dtype == torch.float32 else {"rtol": 2e-2, "atol": 2e-2}
    torch.testing.assert_close(out_native, out_eager, **tol)
    torch.testing.assert_close(x_native.grad, x_eager.grad, **tol)
    torch.testing.assert_close(native.weight.grad, eager.weight.grad, **tol)
    return out_eager, out_native


@pytest.mark.parametrize("norm_cls", [Qwen3MoeRMSNorm, Glm4MoeLiteRMSNorm])
@pytest.mark.parametrize(
    ("act_dtype", "weight_dtype"),
    [(torch.bfloat16, torch.bfloat16), (torch.float32, torch.float32), (torch.bfloat16, torch.float32)],
)
def test_llama_mode_matches_the_llama_family_norms(norm_cls, act_dtype, weight_dtype):
    """An fp32 weight times bf16-cast activations returns fp32, and the native norm must too."""
    torch.manual_seed(0)
    eager = norm_cls(96, eps=1e-6).to(weight_dtype)
    native = _native_rms_norm_class(norm_cls, casting_mode="llama")(96, eps=1e-6).to(weight_dtype)
    _compare(eager, native, act_dtype)


def test_gemma_mode_matches_gptoss_norm():
    torch.manual_seed(0)
    eager = GptOssRMSNorm(96, eps=1e-5).to(torch.bfloat16)
    native = _native_rms_norm_class(GptOssRMSNorm, casting_mode="gemma")(96, eps=1e-5).to(torch.bfloat16)
    _compare(eager, native, torch.bfloat16)


def test_the_casting_mode_is_observable_in_bf16():
    """The modes differ by one bf16 rounding before the multiply, visible with a weight far from 1."""
    torch.manual_seed(0)
    eager = Qwen3MoeRMSNorm(96, eps=1e-6).to(torch.bfloat16)
    llama = _native_rms_norm_class(Qwen3MoeRMSNorm, casting_mode="llama")(96, eps=1e-6).to(torch.bfloat16)
    gemma = _native_rms_norm_class(Qwen3MoeRMSNorm, casting_mode="gemma")(96, eps=1e-6).to(torch.bfloat16)
    with torch.no_grad():
        eager.weight.uniform_(0.3, 3.0)
        llama.weight.copy_(eager.weight)
        gemma.weight.copy_(eager.weight)
    x = (torch.randn(64, 96) * 3).to(torch.bfloat16)
    reference = eager(x)
    llama_mismatch = (llama(x) != reference).float().mean().item()
    gemma_mismatch = (gemma(x) != reference).float().mean().item()
    assert llama_mismatch < gemma_mismatch, (llama_mismatch, gemma_mismatch)


@pytest.mark.parametrize("spec", NATIVE_SPECS, ids=lambda s: s.model_types[0])
def test_the_applier_installs_each_familys_casting_mode(spec):
    """Runs on a stand-in for the modeling module, leaving transformers' classes untouched. A weightless norm has no
    multiply for the mode to place, so it is checked on its own below."""
    module = importlib.import_module(spec.modeling_module)
    staged = SimpleNamespace(__name__=module.__name__, **{name: getattr(module, name) for name in spec.rms_norm})
    apply_fused_modules(staged, spec, {"rms_norm": True})
    other_mode = "llama" if spec.rms_norm_casting_mode == "gemma" else "gemma"
    torch.manual_seed(0)
    x = (torch.randn(64, 96) * 3).to(torch.bfloat16)
    for name in spec.rms_norm:
        eager_cls = getattr(module, name)
        if (spec, name) in WEIGHTLESS_NORMS:
            continue
        eager = eager_cls(96, 1e-6).to(torch.bfloat16)
        installed = getattr(staged, name)(96, 1e-6).to(torch.bfloat16)
        other = _native_rms_norm_class(eager_cls, casting_mode=other_mode)(96, 1e-6).to(torch.bfloat16)
        assert type(installed) is not eager_cls, f"{name}: the applier installed no native norm"
        with torch.no_grad():
            eager.weight.uniform_(0.3, 3.0)
            installed.weight.copy_(eager.weight)
            other.weight.copy_(eager.weight)
        reference = eager(x)
        installed_mismatch = (installed(x) != reference).float().mean().item()
        other_mismatch = (other(x) != reference).float().mean().item()
        assert installed_mismatch < other_mismatch, (
            f"{name}: the installed {spec.rms_norm_casting_mode!r} mode mismatches the eager norm on "
            f"{installed_mismatch:.1%} of outputs, the {other_mode!r} mode on {other_mismatch:.1%}"
        )


def test_inkling2s_weightless_norms_run_natively():
    """Their eager chain of fp32 ops is a measured share of an Inkling-2-Mini step, and nothing else fuses it."""
    names = {name for _, name in WEIGHTLESS_NORMS}
    assert {"Inkling2UnweightedRMSNorm", "Inkling2LoopUnweightedRMSNorm"} <= names, names


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(("spec", "name"), WEIGHTLESS_NORMS, ids=[name for _, name in WEIGHTLESS_NORMS])
def test_a_weightless_norm_runs_natively_at_the_eager_numerics(spec, name, dtype):
    """Both the class swap and the instance patch. An epsilon of the activations' own scale fails a kernel that drops
    it; bf16 agrees to one rounding of the same fp32 result."""
    module = importlib.import_module(spec.modeling_module)
    staged = SimpleNamespace(__name__=module.__name__, **{other: getattr(module, other) for other in spec.rms_norm})
    apply_fused_modules(staged, spec, {"rms_norm": True})
    eager = build_rms_norm(getattr(module, name), 96, 0.5)
    swapped = build_rms_norm(getattr(staged, name), 96, 0.5)
    bound = build_rms_norm(getattr(module, name), 96, 0.5)
    apply_fused_modules_to_model(bound, spec, {"rms_norm": True})
    assert type(swapped).forward is native_rms_norm_forward, f"{name}: the applier installed no native norm"
    assert bound.forward.func is native_rms_norm_forward, f"{name}: the instance patch bound no native norm"
    torch.manual_seed(0)
    x = torch.randn(5, 7, 96).to(dtype)
    grad = torch.randn(5, 7, 96).to(dtype)
    tol = {"rtol": 1e-6, "atol": 1e-6} if dtype == torch.float32 else {"rtol": 8e-3, "atol": 8e-3}
    reference = None
    for norm in (eager, swapped, bound):
        xi = x.clone().requires_grad_()
        out = norm(xi)
        out.backward(grad)
        assert out.dtype == xi.grad.dtype == dtype
        if reference is None:
            reference = out.detach(), xi.grad
            continue
        torch.testing.assert_close(out.detach(), reference[0], **tol)
        torch.testing.assert_close(xi.grad, reference[1], **tol)


def _spec(model_type: str):
    return next(spec for spec in LIGER_FAMILY_SPECS if model_type in spec.model_types)


def _plain_state(module: torch.nn.Module) -> dict:
    return {name: value for name, value in vars(module).items() if name != "forward" and not name.startswith("_")}


@pytest.mark.parametrize(
    ("model_type", "flags", "build", "forward", "hidden"),
    [
        ("qwen3_moe", {"rms_norm": True}, lambda: Qwen3MoeRMSNorm(96, eps=1e-6), native_rms_norm_forward, 96),
        ("laguna", {"rms_norm": True}, lambda: LagunaRMSNorm(96, eps=1e-6), LigerRMSNorm.forward, None),
        (
            "glm5_next",
            {"rms_norm": True},
            lambda: Glm5NextTextRMSNormGated(96, eps=1e-6),
            fused_gated_rms_norm_forward,
            None,
        ),
        (
            "qwen3_5_moe_text",
            {"swiglu": True},
            lambda: Qwen3_5MoeMLP(Qwen3_5MoeTextConfig(**TINY_QWEN35_MOE_CONFIG), intermediate_size=64),
            _fused_glu_forward,
            TINY_QWEN35_MOE_CONFIG["hidden_size"],
        ),
    ],
    ids=("native_norm", "liger_norm", "gated_norm", "fused_glu_mlp"),
)
def test_an_instance_patched_module_survives_torch_save_and_load(model_type, flags, build, forward, hidden):
    """A bound method pickles as a name lookup, so ``torch.load`` fails or silently binds the class's forward. Liger
    and fla kernels are Triton, so those are checked for the binding."""
    torch.manual_seed(0)
    module = build()
    apply_fused_modules_to_model(module, _spec(model_type), flags)
    assert isinstance(module.forward, functools.partial) and module.forward.func is forward, (
        "the instance patch bound no toolkit forward"
    )
    buffer = io.BytesIO()
    torch.save(module, buffer)
    buffer.seek(0)
    loaded = torch.load(buffer, weights_only=False)
    assert isinstance(loaded.forward, functools.partial)
    assert loaded.forward.func is forward and loaded.forward.args == (loaded,)
    assert _plain_state(loaded) == _plain_state(module)
    if hidden is not None:
        x = torch.randn(3, 5, hidden)
        assert torch.equal(loaded(x), module(x))


@pytest.mark.parametrize(
    "spec",
    [s for s in LIGER_FAMILY_SPECS if s.modeling_module and s.rms_norm and s.rms_norm_kernel == "liger"],
    ids=lambda s: s.model_types[0],
)
def test_an_instance_patched_liger_norm_runs_the_specs_variant_at_its_own_epsilon(spec):
    """The spec's offset and casting mode select the kernel's variant."""
    module = importlib.import_module(spec.modeling_module)
    for name in spec.rms_norm:
        norm = getattr(module, name)(16, 3e-6)
        apply_fused_modules_to_model(norm, spec, {"rms_norm": True})
        assert norm.forward.func is LigerRMSNorm.forward
        configured = {attr: getattr(norm, attr) for attr in ("variance_epsilon", "offset", "casting_mode")}
        assert configured == {
            "variance_epsilon": 3e-6,
            "offset": spec.rms_norm_offset,
            "casting_mode": spec.rms_norm_casting_mode,
        }, f"{name}: {configured}"


def test_an_instance_patched_fused_loss_head_refuses_torch_load():
    """Its forward is a per-family closure no pickle can reference, and it must not come back running the unfused
    head."""
    model = LagunaForCausalLM(LagunaConfig(**TINY_LAGUNA_CONFIG))
    apply_fused_modules_to_model(model, _spec("laguna"), {"fused_linear_cross_entropy": True})
    buffer = io.BytesIO()
    torch.save(model, buffer)
    buffer.seek(0)
    with pytest.raises(AttributeError, match="lce_forward"):
        torch.load(buffer, weights_only=False)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
