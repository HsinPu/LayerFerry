"""Explicit built-ins only; unsupported architectures fail without fallback."""
from .base import ModelAdapter
from .olmoe import OlmoeAdapter
from .qwen3_moe import Qwen3MoeAdapter
from .qwen4_exp import Qwen4ExpAdapter

_BUILTINS: dict[str, ModelAdapter] = {"olmoe": OlmoeAdapter(), "qwen3moe": Qwen3MoeAdapter(), "qwen4exp": Qwen4ExpAdapter()}

def get_adapter(architecture: str) -> ModelAdapter:
    if not isinstance(architecture, str) or architecture not in _BUILTINS:
        raise ValueError(f"Unsupported model adapter: {architecture!r}")
    return _BUILTINS[architecture]
