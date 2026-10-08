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

@pytest.mark.parametrize("explicit", [False, True])
def test_old_qwen_model_is_rejected_even_with_explicit_adapter(tmp_path, explicit):
    from layerferry.models.adapters.qwen3_moe import Qwen3MoeAdapter
    path = tmp_path / "qwen.gguf"
    make_qwen(path)
    options = {"adapter": Qwen3MoeAdapter()} if explicit else {}
    with pytest.raises(ValueError, match="Unsupported"):
        GGUFModelStore(path, **options)


def test_flash_policy_does_not_require_nonexistent_special_tokens_map(tokenizer_assets):
    assets = tokenizer_assets
    assets.source["tokenizer_files"] = [entry for entry in assets.source["tokenizer_files"]
                                         if entry["file"] != "special_tokens_map.json"]
    (assets.directory / "special_tokens_map.json").unlink()
    payloads = (("merges.txt", "a b\nab c\n"), ("vocab.json", json.dumps(assets.vocab)),
                ("chat_template.jinja", "{{ messages }}"))
    for name, payload in payloads:
        path = assets.directory / name
        path.write_text(payload, encoding="utf-8")
        assets.source["tokenizer_files"].append({"file": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    assets.manifest_path.write_text(json.dumps(assets.source), encoding="utf-8")
    receipt = validate_tokenizer_sidecar(assets.store, assets.tokenizer, assets.directory,
                                         required_files=get_adapter("qwen4exp").tokenizer_files)
    assert receipt["verified"]
    with pytest.raises(ValueError, match="omits required assets"):
        validate_tokenizer_sidecar(assets.store, assets.tokenizer, assets.directory)


def test_flash_budget_and_generation_use_the_same_nonthinking_template():
    calls = []
    tokenizer = SimpleNamespace(apply_chat_template=lambda *a, **kw: calls.append(kw) or [1, 2])
    adapter = get_adapter("qwen4exp")
    assert adapter.format_prompt(tokenizer, [{"role": "user", "content": "hello"}]) == [1, 2]
    assert calls == [{"tokenize": True, "add_generation_prompt": True, "enable_thinking": False}]
    assert not adapter.capabilities()["reasoning"]
