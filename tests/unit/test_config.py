from pathlib import Path
import pytest
from layerferry.config import EngineConfig, load_config


def test_rejects_unsupported_capabilities():
    config = EngineConfig()
    config.runtime.active_requests = 2
    with pytest.raises(ValueError, match="one active"):
        config.validate()


def test_nan_cache_rejected():
    config = EngineConfig()
    config.expert_cache.capacity_gib = float("nan")
    with pytest.raises(ValueError, match="finite"):
        config.validate()


def test_unknown_config_section(tmp_path: Path):
    path = tmp_path / "test.yaml"
    path.write_text("made_up: {}", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown"):
        load_config(path)


def test_model_path_resolves_at_project_root():
    config = EngineConfig(root=Path("C:/project"))
    assert config.resolve("models/test.gguf") == Path("C:/project/models/test.gguf")


@pytest.mark.parametrize("value", [128.5, True])
def test_chunk_requires_integer(value):
    config = EngineConfig()
    config.runtime.prefill_chunk_tokens = value
    with pytest.raises(ValueError, match="integer"):
        config.validate()


def test_hybrid_defaults_preserve_gpu_only_and_roundtrip(tmp_path):
    import yaml
    config = EngineConfig()
    assert config.expert_execution.mode == "gpu_only"
    config.expert_execution.mode = "hybrid"
    config.expert_execution.fixed_cpu_miss_fraction = 0.25
    config.cpu_backend.implementation = "ggml_quant"
    config.validate()
    values = config.to_dict()
    values.pop("root")
    file = tmp_path / "hybrid.yaml"
    file.write_text(yaml.safe_dump(values), encoding="utf-8")
    loaded = load_config(file)
    assert loaded.expert_execution.fixed_cpu_miss_fraction == 0.25
    assert loaded.cpu_backend.implementation == "ggml_quant"


@pytest.mark.parametrize("field,value", [("fixed_cpu_miss_fraction", float("nan")),
    ("fixed_cpu_miss_fraction", -0.1), ("fixed_cpu_miss_fraction", 1.1),
    ("fixed_cpu_miss_fraction", True), ("overlap", 1), ("mode", "cpu_magic"),
    ("hybrid_phases", ["prefill"]), ("miss_policy", "auto")])
def test_reject_invalid_expert_execution(field, value):
    config = EngineConfig()
    setattr(config.expert_execution, field, value)
    with pytest.raises(ValueError):
        config.validate()


@pytest.mark.parametrize("field,value", [("native_threads", True), ("native_threads", 0),
    ("max_inflight_jobs", 2), ("scratch_mib", 0), ("implementation", "unsupported"),
    ("placement", "numa:0")])
def test_reject_invalid_cpu_backend(field, value):
    config = EngineConfig()
    setattr(config.cpu_backend, field, value)
    with pytest.raises(ValueError):
        config.validate()


@pytest.mark.parametrize("threads,valid", [(72, True), (73, False)])
def test_native_thread_limit_matches_backend(threads, valid):
    config = EngineConfig()
    config.expert_execution.mode = "hybrid"
    config.cpu_backend.implementation = "ggml_quant"
    config.cpu_backend.native_threads = threads
    if valid:
        config.validate()
    else:
        with pytest.raises(ValueError, match="between 1 and 72"):
            config.validate()
