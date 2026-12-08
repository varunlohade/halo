"""The Liger applier a model type resolves to, as the toolkit's dispatch resolves one, and the norms a spec names."""

import inspect

from halo.model_loading.liger.dispatch import _resolve_applier


def liger_applier(model_type: str):
    """The Liger applier claiming ``model_type``, toolkit first, or None."""
    return _resolve_applier(model_type, None)[1]


def build_rms_norm(cls: type, hidden_size: int, eps: float):
    """One of a spec's ``rms_norm`` classes; a weightless one (Inkling 2's ``UnweightedRMSNorm``) takes no width."""
    if list(inspect.signature(cls).parameters) == ["eps"]:
        return cls(eps=eps)
    return cls(hidden_size, eps)
