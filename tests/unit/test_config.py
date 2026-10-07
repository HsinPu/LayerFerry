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
