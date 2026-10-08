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
class ExpertExecutionConfig:
    mode: str = "gpu_only"
    hybrid_phases: list[str] = field(default_factory=lambda: ["decode"])
    miss_policy: str = "fixed"
    fixed_cpu_miss_fraction: float = 0.5
    overlap: bool = False


@dataclass
class CPUBackendConfig:
    implementation: str = "reference_fp32"
    native_threads: int = 8
    max_inflight_jobs: int = 1
    scratch_mib: int = 64
    placement: str = "system"


@dataclass
class HybridBufferConfig:
    pinned_mib: int = 16
    ring_slots: int = 2
    gpu_workspace_mib: int = 64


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
    expert_execution: ExpertExecutionConfig = field(default_factory=ExpertExecutionConfig)
    cpu_backend: CPUBackendConfig = field(default_factory=CPUBackendConfig)
    hybrid_buffers: HybridBufferConfig = field(default_factory=HybridBufferConfig)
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
        for section, names in ((self.cpu_backend, ("native_threads", "max_inflight_jobs", "scratch_mib")),
                               (self.hybrid_buffers, ("pinned_mib", "ring_slots", "gpu_workspace_mib"))):
            for name in names:
                if type(getattr(section, name)) is not int:
                    raise ValueError(f"{name} must be an integer")
        execution = self.expert_execution
        if execution.mode not in {"gpu_only", "hybrid"}:
            raise ValueError("expert execution mode must be gpu_only or hybrid")
        if execution.hybrid_phases != ["decode"]:
            raise ValueError("Hybrid experts currently support only decode")
        if execution.miss_policy != "fixed":
            raise ValueError("Only fixed miss policy is enabled; auto requires calibrated quality and performance evidence")
        fraction = execution.fixed_cpu_miss_fraction
        if type(fraction) not in (int, float) or not math.isfinite(fraction) or not 0 <= fraction <= 1:
            raise ValueError("fixed_cpu_miss_fraction must be finite and between 0 and 1")
        if type(execution.overlap) is not bool:
            raise ValueError("overlap must be a boolean")
        if self.cpu_backend.implementation not in {"reference_fp32", "ggml_quant"}:
            raise ValueError("Unsupported CPU expert implementation")
        if not 1 <= self.cpu_backend.native_threads <= 72:
            raise ValueError("native_threads must be between 1 and 72")
        if self.cpu_backend.max_inflight_jobs != 1:
            raise ValueError("Only one in-flight CPU expert job is supported")
        if self.cpu_backend.scratch_mib < 1 or self.hybrid_buffers.pinned_mib < 1 or self.hybrid_buffers.gpu_workspace_mib < 1:
            raise ValueError("CPU scratch and hybrid buffer budgets must be positive")
        if self.hybrid_buffers.ring_slots != 2:
            raise ValueError("The first hybrid backend requires two ring slots")
        if self.cpu_backend.placement != "system":
            raise ValueError("Only system CPU placement is enabled until NUMA affinity is calibrated")
        if type(self.transfer.async_copy) is not bool:
            raise ValueError("async_copy must be a boolean")
        if self.sampling.seed is not None and (type(self.sampling.seed) is not int or
                not -(2 ** 63) <= self.sampling.seed < 2 ** 64):
            raise ValueError("seed must be a supported 64-bit integer")
        from layerferry.models.adapters.registry import get_adapter
        get_adapter(self.model.adapter)
        if self.model.weight_format != "gguf":
            raise ValueError("Only GGUF weights are supported")
        if self.model.adapter == "qwen4exp":
            if self.model.compute_dtype != "float32":
                raise ValueError("Experimental Flash-Next reference compute requires float32")
            if self.expert_execution.mode != "gpu_only":
                raise ValueError("Flash-Next Q2_0 hybrid CPU dispatch is not implemented")
        elif self.model.compute_dtype != "float16":
            raise ValueError("Only float16 compute is implemented for OLMoE and Qwen3")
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
               "transfer": TransferConfig, "serving": ServingConfig, "sampling": SamplingConfig,
               "expert_execution": ExpertExecutionConfig, "cpu_backend": CPUBackendConfig,
               "hybrid_buffers": HybridBufferConfig}
    unknown = set(data) - set(classes)
    if unknown:
        raise ValueError(f"Unknown config sections: {sorted(unknown)}")
    config = EngineConfig(root=root, **{key: classes[key](**value) for key, value in data.items()})
    config.validate()
    return config
