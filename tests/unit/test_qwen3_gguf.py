"""Qwen GGUF geometry differs from OLMoE even when hidden/head counts look similar."""
import hashlib, json
from types import SimpleNamespace
import gguf
import numpy as np
import pytest
from layerferry.config import EngineConfig
from layerferry.models.adapters.registry import get_adapter
from layerferry.weights.store import GGUFModelStore
from layerferry.weights.tokenizer_validation import validate_tokenizer_sidecar
from test_gguf_store import tokenizer_assets

def make_qwen(path, *, missing=None, bad_norm=False, metadata_override=None):
    writer = gguf.GGUFWriter(path, "qwen3moe")
    ints = {"block_count": 1, "expert_count": 2, "expert_used_count": 2, "embedding_length": 256,
            "feed_forward_length": 2048, "expert_feed_forward_length": 256,
            "attention.head_count": 4, "attention.head_count_kv": 2,
            "attention.key_length": 128, "attention.value_length": 128, "context_length": 64}
    ints.update(metadata_override or {})
    for key, value in ints.items():
        writer.add_uint32("qwen3moe." + key, value)
    writer.add_float32("qwen3moe.attention.layer_norm_rms_epsilon", 1e-6)
    writer.add_float32("qwen3moe.rope.freq_base", 1000000)
    writer.add_array("tokenizer.ggml.tokens", ["a", "b", "c", "eos"])
    writer.add_uint32("tokenizer.ggml.eos_token_id", 3)
    shapes = {"token_embd.weight": (4, 256), "output_norm.weight": (256,), "output.weight": (4, 256),
              "blk.0.attn_norm.weight": (256,), "blk.0.attn_q.weight": (512, 256),
              "blk.0.attn_k.weight": (256, 256), "blk.0.attn_v.weight": (256, 256),
              "blk.0.attn_output.weight": (256, 512), "blk.0.attn_q_norm.weight": (128,),
              "blk.0.attn_k_norm.weight": (128,), "blk.0.ffn_norm.weight": (256,),
              "blk.0.ffn_gate_inp.weight": (2, 256), "blk.0.ffn_gate_exps.weight": (2, 256, 256),
              "blk.0.ffn_up_exps.weight": (2, 256, 256), "blk.0.ffn_down_exps.weight": (2, 256, 256)}
    for name, shape in shapes.items():
        if name == missing:
            continue
        if bad_norm and name == "blk.0.attn_q_norm.weight":
            shape = (512,)
        data = np.ones(shape, dtype=np.float32 if len(shape) == 1 else np.float16) * .01
        writer.add_tensor(name, data)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

def test_qwen_full_fixture_uses_expert_width_and_explicit_head_dimension(tmp_path):
    path = tmp_path / "qwen.gguf"
    make_qwen(path)
    store = GGUFModelStore(path, adapter=get_adapter("qwen3moe"))
    assert store.manifest.architecture == "qwen3moe"
    assert store.manifest.head_dim == 128 and store.manifest.head_dim != 256 // 4
    assert store.manifest.n_ff == 256 and store.manifest.norm_topk_prob
    assert store.manifest.schema_version == 2 and store.manifest.layout_version == 1
    assert store.tensors["blk.0.attn_q.weight"].shape == (512, 256)
    assert store.experts[0, 1].gate.shape == (256, 256)
    assert len(store.experts) == 2

@pytest.mark.parametrize("kwargs,match", [
    ({"bad_norm": True}, "expected Torch shape"),
    ({"missing": "blk.0.ffn_up_exps.weight"}, "missing"),
    ({"metadata_override": {"attention.value_length": 64}}, "Different key/value"),
    ({"metadata_override": {"expert_used_count": 3}}, "Inconsistent"),
])
def test_qwen_rejects_invalid_geometry(tmp_path, kwargs, match):
    path = tmp_path / "bad.gguf"
    make_qwen(path, **kwargs)
    with pytest.raises(ValueError, match=match):
        GGUFModelStore(path)

def test_configured_adapter_must_match_file(tmp_path):
    path = tmp_path / "qwen.gguf"
    make_qwen(path)
    with pytest.raises(ValueError, match="disagrees with GGUF architecture"):
        GGUFModelStore(path, adapter=get_adapter("olmoe"))

def test_qwen_policy_does_not_require_nonexistent_special_tokens_map(tokenizer_assets):
    assets = tokenizer_assets
    assets.source["tokenizer_files"] = [entry for entry in assets.source["tokenizer_files"]
                                         if entry["file"] != "special_tokens_map.json"]
    (assets.directory / "special_tokens_map.json").unlink()
    for name, payload in (("merges.txt", "a b\nab c\n"), ("vocab.json", json.dumps(assets.vocab))):
        path = assets.directory / name
        path.write_text(payload, encoding="utf-8")
        assets.source["tokenizer_files"].append({"file": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    assets.manifest_path.write_text(json.dumps(assets.source), encoding="utf-8")
    receipt = validate_tokenizer_sidecar(assets.store, assets.tokenizer, assets.directory,
                                         required_files=get_adapter("qwen3moe").tokenizer_files)
    assert receipt["verified"]
    with pytest.raises(ValueError, match="omits required assets"):
        validate_tokenizer_sidecar(assets.store, assets.tokenizer, assets.directory)

def test_qwen_budget_and_generation_use_the_same_nonthinking_template():
    calls = []
    tokenizer = SimpleNamespace(apply_chat_template=lambda *a, **kw: calls.append(kw) or [1, 2])
    adapter = get_adapter("qwen3moe")
    assert adapter.format_prompt(tokenizer, [{"role": "user", "content": "hello"}]) == [1, 2]
    assert calls == [{"tokenize": True, "add_generation_prompt": True, "enable_thinking": False}]
    config = EngineConfig()
    config.model.adapter = "qwen3moe"
    config.validate()
    assert not adapter.capabilities()["reasoning"]
