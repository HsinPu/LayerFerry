from types import SimpleNamespace
import pytest
import torch

from layerferry.config import EngineConfig
from layerferry.models.adapters.registry import get_adapter
from layerferry.models.common import KVState
from layerferry.models.olmoe import KVState as LegacyState

def test_registry_fails_without_olmoe_fallback():
    with pytest.raises(ValueError, match="Unsupported model adapter"):
        get_adapter("llama")
    config = EngineConfig()
    config.model.adapter = "unknown"
    with pytest.raises(ValueError, match="Unsupported model adapter"):
        config.validate()

def test_flash_template_disables_thinking():
    calls = []
    tokenizer = SimpleNamespace(apply_chat_template=lambda *args, **kw: calls.append((args, kw)) or [2])
    messages = [{"role": "user", "content": "hello"}]
    assert get_adapter("qwen4exp").format_prompt(tokenizer, messages) == [2]
    assert calls == [((messages,), {"tokenize": True, "add_generation_prompt": True, "enable_thinking": False})]

def test_state_clear_and_legacy_import_are_compatible():
    assert LegacyState is KVState
    state = KVState.empty(2)
    state.keys[0] = torch.zeros((1, 4, 3, 8))
    state.values[0] = torch.zeros_like(state.keys[0])
    state.length = 3
    assert state.nbytes == 768
    state.clear()
    assert state.length == state.nbytes == 0 and not state.keys and not state.values


def test_reload_resolves_current_model_adapter_before_reading_weights(monkeypatch, tmp_path):
    from layerferry.runtime import runner
    config = EngineConfig()
    engine = runner.Engine(config)
    monkeypatch.setattr(engine, "_release_runtime", lambda: [])
    monkeypatch.setattr(runner.torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        engine.load()
    # A failed or unloaded engine may be retried with a different model profile.
    config.model.adapter = "qwen4exp"
    config.model.id = "flash-retry"
    model_path = tmp_path / "weights.gguf"
    model_path.write_bytes(b"fixture")
    config.model.local_path = str(model_path)
    monkeypatch.setattr(runner.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(runner.torch.cuda, "set_device", lambda *_: None)
    monkeypatch.setattr(runner.torch, "set_num_threads", lambda *_: None)
    calls = []
    def read_store(path, **options):
        calls.append((path, options["adapter"].architecture))
        raise ValueError("stop at store boundary")
    monkeypatch.setattr(runner, "GGUFModelStore", read_store)
    with pytest.raises(ValueError, match="stop at store boundary"):
        engine.load()
    assert calls == [(model_path, "qwen4exp")]
    assert engine.adapter.architecture == "qwen4exp" and engine.model_id == "flash-retry"
    assert engine.status()["state"] == "Error" and not engine.ready
