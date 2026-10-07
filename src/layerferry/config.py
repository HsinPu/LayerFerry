"""Validated local configuration. All paths resolve against the project root."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import math
import yaml


@dataclass
class ModelConfig:
    id: str = "layerferry-olmoe"
    source_repo: str = "bartowski/OLMoE-1B-7B-0924-Instruct-GGUF"
    local_path: str = "models/allenai/OLMoE-1B-7B-0924-Instruct/quantized/bartowski/Q4_K_M/OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf"
    tokenizer_path: str = "models/allenai/OLMoE-1B-7B-0924-Instruct/quantized/bartowski/Q4_K_M/tokenizer"
    prepared_dir: str = "models/allenai/OLMoE-1B-7B-0924-Instruct/prepared"
    expected_sha256: str = "3bd9ec48045f526508956ef663c5c11dbb3ef791a06f4e10a6be88379c40e1fe"
    revision: str = "7448e4317d367a3d6838fe367fe996758da6fc6e"
    adapter: str = "olmoe"
    weight_format: str = "gguf"
    quantization_label: str = "Q4_K_M"
    compute_dtype: str = "float16"


@dataclass
class RuntimeConfig:
    device: str = "cuda:0"
    max_context: int = 2048
    prefill_chunk_tokens: int = 128
    active_requests: int = 1
    cpu_threads: int = 8


@dataclass
class CacheConfig:
    storage: str = "packed"
    capacity_gib: float = 2.0
    policy: str = "per_layer_lru"


@dataclass
class TransferConfig:
    pinned_pool_mib: int = 64
    async_copy: bool = False


@dataclass
class ServingConfig:
    host: str = "127.0.0.1"
    port: int = 8082
    queue_depth: int = 4
    request_history: int = 200
    web_dist: str = "web/dist"


@dataclass
class SamplingConfig:
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20
    max_tokens: int = 256
    seed: int | None = None


@dataclass
class EngineConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    expert_cache: CacheConfig = field(default_factory=CacheConfig)
    transfer: TransferConfig = field(default_factory=TransferConfig)
    serving: ServingConfig = field(default_factory=ServingConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[2])

    def resolve(self, path: str) -> Path:
        result = Path(path)
        return result if result.is_absolute() else (self.root / result).resolve()

    def to_dict(self) -> dict:
        result = asdict(self)
        result["root"] = str(self.root)
        return result

    def validate(self) -> None:
        for section, names in ((self.runtime, ("max_context", "prefill_chunk_tokens", "active_requests", "cpu_threads")),
                               (self.transfer, ("pinned_pool_mib",)),
                               (self.serving, ("port", "queue_depth", "request_history")),
                               (self.sampling, ("top_k", "max_tokens"))):
            for name in names:
                if type(getattr(section, name)) is not int:
                    raise ValueError(f"{name} must be an integer")
        if type(self.transfer.async_copy) is not bool:
            raise ValueError("async_copy must be a boolean")
        if self.sampling.seed is not None and (type(self.sampling.seed) is not int or
                not -(2 ** 63) <= self.sampling.seed < 2 ** 64):
            raise ValueError("seed must be a supported 64-bit integer")
        if self.model.adapter != "olmoe" or self.model.weight_format != "gguf":
            raise ValueError("First version supports only the OLMoE GGUF adapter")
        if self.model.compute_dtype != "float16":
            raise ValueError("Only float16 compute is implemented")
        if not self.runtime.device.startswith("cuda"):
            raise ValueError("A CUDA device is required for inference")
        if not 1 <= self.runtime.max_context <= 4096:
            raise ValueError("max_context must be between 1 and 4096")
        if not 1 <= self.runtime.prefill_chunk_tokens <= self.runtime.max_context:
            raise ValueError("prefill_chunk_tokens must fit within max_context")
        if self.runtime.active_requests != 1:
            raise ValueError("Only one active GPU request is supported")
        if self.runtime.cpu_threads < 1:
            raise ValueError("cpu_threads must be positive")
        if not math.isfinite(self.expert_cache.capacity_gib) or self.expert_cache.capacity_gib < 0:
            raise ValueError("cache capacity must be finite and nonnegative")
        if self.expert_cache.storage != "packed" or self.expert_cache.policy != "per_layer_lru":
            raise ValueError("Only packed per_layer_lru cache is implemented")
        if self.transfer.pinned_pool_mib < 1:
            raise ValueError("pinned_pool_mib must be positive")
        if self.serving.host not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("First version binds only to localhost")
        if not 1 <= self.serving.port <= 65535 or self.serving.queue_depth < 1:
            raise ValueError("Invalid serving port or queue depth")
        if self.serving.request_history < 1:
            raise ValueError("request_history must be positive")
        if not math.isfinite(self.sampling.temperature) or not math.isfinite(self.sampling.top_p) or not 0 <= self.sampling.temperature <= 2 or not 0 < self.sampling.top_p <= 1:
            raise ValueError("Invalid sampling temperature or top_p")
        if self.sampling.top_k < 0 or self.sampling.max_tokens < 1:
            raise ValueError("Invalid sampling top_k or max_tokens")


def load_config(path: str | Path | None = None) -> EngineConfig:
    root = Path(__file__).resolve().parents[2]
    if path is None:
        path = root / "configs/default.yaml"
    path = Path(path).resolve()
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    classes = {"model": ModelConfig, "runtime": RuntimeConfig, "expert_cache": CacheConfig,
               "transfer": TransferConfig, "serving": ServingConfig, "sampling": SamplingConfig}
    unknown = set(data) - set(classes)
    if unknown:
        raise ValueError(f"Unknown config sections: {sorted(unknown)}")
    config = EngineConfig(root=root, **{key: classes[key](**value) for key, value in data.items()})
    config.validate()
    return config
