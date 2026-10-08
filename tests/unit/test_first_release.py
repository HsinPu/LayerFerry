"""The first release has one supported model through every public model boundary."""
from pathlib import Path
from types import SimpleNamespace
import gguf
import pytest
from layerferry.config import EngineConfig, load_config
from layerferry.models.adapters.registry import get_adapter
from layerferry.runtime.runner import Engine
from layerferry.weights.store import GGUFModelStore
from layerferry.weights.flash_loader import read_flash_gguf

ROOT = Path(__file__).parents[2]


def test_default_dataclasses_yaml_and_explicit_flash_profile_are_equivalent():
    defaults = EngineConfig()
    configured = load_config()
    explicit = load_config(ROOT / "configs/qwen38-flash-next-gpu.yaml")
    assert defaults.to_dict() == configured.to_dict() == explicit.to_dict()
    assert configured.model.adapter == "qwen4exp"
    assert configured.model.id == "layerferry-qwen38-flash-next-q2"
    assert configured.serving.port == 8083
    assert configured.runtime.max_context == 512
    assert configured.expert_cache.capacity_gib == .5
    assert configured.model.compute_dtype == "float32"
    about = Engine(configured).about()
    assert about["model"]["adapter"] == "qwen4exp"
    assert not about["cpu_backend"]["enabled"]


@pytest.mark.parametrize("architecture", ["olmoe", "qwen3moe", "llama", None])
def test_registry_rejects_every_legacy_or_foreign_architecture(architecture):
    with pytest.raises(ValueError, match="supports only Qwen3.8-Flash-Next"):
        get_adapter(architecture)


@pytest.mark.parametrize("profile", ["hybrid-native.yaml", "hybrid-reference.yaml", "qwen3-moe-gpu.yaml", "qwen3-moe-hybrid.yaml"])
def test_historical_profiles_are_not_supported(profile):
    with pytest.raises(ValueError, match="Unsupported model adapter|hybrid CPU"):
        load_config(ROOT / "configs" / profile)


@pytest.mark.parametrize("architecture", ["olmoe", "qwen3moe"])
def test_old_gguf_and_explicit_adapter_are_rejected(tmp_path, architecture):
    file = tmp_path / "legacy.gguf"
    writer = gguf.GGUFWriter(file, architecture)
    writer.write_header_to_file(); writer.write_kv_data_to_file(); writer.write_tensors_to_file(); writer.close()
    with pytest.raises(ValueError, match="Unsupported GGUF architecture"):
        GGUFModelStore(file)
    for reader in (GGUFModelStore, read_flash_gguf):
        with pytest.raises(ValueError, match="Unsupported model adapter"):
            reader(file, adapter=SimpleNamespace(architecture=architecture))
    config = EngineConfig()
    config.model.adapter = architecture
    with pytest.raises(ValueError, match="Unsupported model adapter"):
        Engine(config)


def test_generic_validation_uses_the_flash_validator():
    from scripts import validate_flash_model, validate_model
    assert validate_model.main is validate_flash_model.main
