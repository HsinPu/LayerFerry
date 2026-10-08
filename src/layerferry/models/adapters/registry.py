"""First-release model boundary. Historical adapters are not registered."""
from .base import ModelAdapter
from .qwen4_exp import Qwen4ExpAdapter

_BUILTINS: dict[str, ModelAdapter] = {"qwen4exp": Qwen4ExpAdapter()}


def get_adapter(architecture: str) -> ModelAdapter:
    if not isinstance(architecture, str) or architecture not in _BUILTINS:
        raise ValueError(
            f"Unsupported model adapter: {architecture!r}; this release supports only "
            "Qwen3.8-Flash-Next (qwen4exp)"
        )
    return _BUILTINS[architecture]
