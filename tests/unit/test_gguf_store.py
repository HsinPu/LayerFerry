"""Complete Flash-Next fixtures prove ownership, manifests and rejection paths."""
import hashlib
import json
import struct
from types import SimpleNamespace
import gguf
import numpy as np
import pytest
import torch
from tests.flash_fixture import make_flash
from layerferry.weights.store import GGUFModelStore
from layerferry.weights.types import PackedTensor
from layerferry.weights.extended_reader import ExtendedGGUFReader
from layerferry.weights.tokenizer_validation import validate_tokenizer_sidecar


def test_complete_model_exact_slices_owned_bytes_and_manifest(tmp_path):
    first, second, originals, _ = make_flash(tmp_path, experts_q2=True)
    expected_hash = hashlib.sha256(first.read_bytes()).hexdigest()
    store = GGUFModelStore(first, tmp_path / "prepared", expected_hash)
    assert store.manifest.quantization_types == ("F32", "Q2_0")
    assert store.manifest.sha256 == expected_hash
    assert store.manifest.n_layers == 2 and store.manifest.n_experts == 4
    assert store.manifest.eos_ids == (3,)
    assert len(store.experts) == 8
    for layer in range(2):
        for expert_id in range(4):
            expert = store.experts[layer, expert_id]
            assert expert.gate.shape == (64, 128) and expert.down.shape == (128, 64)
            for projection in ("gate", "up", "down"):
                packed = getattr(expert, projection)
                blocks = originals[f"blk.{layer}.ffn_{projection}_exps.weight"].reshape(4, -1)
                np.testing.assert_array_equal(packed.data, blocks[expert_id])
                assert packed.data.flags.owndata and packed.data.flags.c_contiguous
                assert not packed.data.flags.writeable
                with pytest.raises(ValueError):
                    packed.data[0] = 1
    saved = json.loads((tmp_path / "prepared" / f"manifest-{expected_hash}.json").read_text())
    down_info = next(t for t in saved["tensors"] if "down_exps" in t["name"])
    assert down_info["ggml_shape"] == [64, 128, 4]
    assert len(saved["shards"]) == 2
    assert store.inspect()["expert_packed_bytes"] == sum(e.nbytes for e in store.experts.values())
    expected = store.experts[0, 1].gate.data.copy()
    # The owned first shard may be deleted while the separate PLE mapping stays live.
    first.unlink()
    np.testing.assert_array_equal(store.experts[0, 1].gate.data, expected)
    store.close()
    second.unlink()


def test_dense_cpu_oracle_runs_once_for_nonexperts(tmp_path, monkeypatch):
    first, _, originals, _ = make_flash(tmp_path)
    store = GGUFModelStore(first)
    calls = []
    original_dequantize = gguf.quants.dequantize
    def counted(*args, **kwargs):
        calls.append(1)
        return original_dequantize(*args, **kwargs)
    monkeypatch.setattr(gguf.quants, "dequantize", counted)
    name = "token_embd.weight"
    actual = store.dense(name, dtype=torch.float32)
    np.testing.assert_array_equal(actual.numpy(), originals[name])
    store.dense(name, dtype=torch.float16)
    assert len(calls) == 1
    assert store.inspect()["dense_cpu_cache_bytes"] == 64 * 128 * 4
    store.clear_dense_cache()
    assert store.inspect()["dense_cpu_cache_bytes"] == 0
    store.dense(name, dtype=torch.float32)
    assert len(calls) == 2
    with pytest.raises(KeyError): store.dense("blk.0.ffn_gate_exps.weight")
    store.close()


@pytest.mark.parametrize("kwargs,match", [
    ({"missing": "blk.0.ffn_up_exps.weight"}, "missing"),
    ({"bad_shape": "blk.0.ffn_down_exps.weight"}, "expected Torch shape"),
])
def test_rejects_unsupported_model_layout(tmp_path, kwargs, match):
    first, _, _, _ = make_flash(tmp_path, **kwargs)
    with pytest.raises(ValueError, match=match): GGUFModelStore(first)


@pytest.mark.parametrize("header", [b"bad!" + struct.pack("<I", 3), b"GGUF" + struct.pack("<I", 2),
                                    b"GGUF" + struct.pack(">I", 3)])
def test_rejects_magic_version_and_endian(tmp_path, header):
    path = tmp_path / "bad.gguf"
    path.write_bytes(header + bytes(16))
    with pytest.raises(ValueError, match="header|little-endian GGUF version 3"):
        GGUFModelStore(path)


def test_rejects_hash_truncation_and_overlapping_offsets(tmp_path):
    first, _, _, _ = make_flash(tmp_path)
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        GGUFModelStore(first, expected_sha256="0" * 64)
    original = first.read_bytes()
    reader = ExtendedGGUFReader(first)
    tensor = reader.tensors[-1]
    offset_field = tensor.field.offset + sum(part.nbytes for part in tensor.field.parts[:-1])
    del tensor, reader
    with first.open("r+b") as target:
        target.seek(offset_field)
        target.write(struct.pack("<Q", 0))
    with pytest.raises(ValueError, match="Overlapping"): GGUFModelStore(first)
    first.write_bytes(original[:-256])
    with pytest.raises(ValueError, match="Invalid GGUF structure|bounds"): GGUFModelStore(first)


def test_packed_tensor_copies_source_and_enforces_block_size():
    source = np.zeros(18, dtype=np.uint8)
    packed = PackedTensor("example", (64,), "Q2_0", source)
    source[0] = 42
    assert packed.data[0] == 0
    with pytest.raises(ValueError, match="row width"): PackedTensor("bad", (63,), "Q2_0", source)
    with pytest.raises(ValueError, match="raw uint8"):
        PackedTensor("bad", (64,), "Q2_0", np.zeros(18, dtype=np.int8))


def test_source_revision_is_bound_to_verified_bytes(tmp_path):
    first, second, _, _ = make_flash(tmp_path)
    files = [{"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "size": p.stat().st_size}
             for p in (first, second)]
    provenance = {"files": files, "total_size": sum(f["size"] for f in files),
                  "revision": "a" * 40, "source_repo": "test/model"}
    sidecar = tmp_path / "download-manifest.json"
    sidecar.write_text(json.dumps(provenance))
    store = GGUFModelStore(first)
    assert store.manifest.revision == "a" * 40 and store.manifest.source_repo == "test/model"
    store.close()
    provenance["files"][0]["sha256"] = "0" * 64
    sidecar.write_text(json.dumps(provenance))
    with pytest.raises(ValueError, match="sidecar does not match"): GGUFModelStore(first)


@pytest.fixture
def tokenizer_assets(tmp_path):
    """Identity is already validated by store; this fixture isolates sidecars."""
    path = tmp_path / "bound.gguf"
    path.write_bytes(b"locally verified model identity")
    directory = tmp_path / "tokenizer"
    directory.mkdir()
    tokens = ["a", "b", "c", "ab", "abc", "<|endoftext|>", "[PAD6]"]
    vocab = {token: token_id for token_id, token in enumerate(tokens[:-1])}
    raw = {"model": {"type": "BPE", "vocab": vocab, "merges": ["a b", "ab c"]}}
    loaded = {"model": {"type": "BPE", "vocab": vocab, "merges": [["a", "b"], ["ab", "c"]]}}
    payloads = {
        "config.json": {"model_type": "olmoe"}, "tokenizer.json": raw,
        "tokenizer_config.json": {"tokenizer_class": "PreTrainedTokenizerFast"},
        "special_tokens_map.json": {"eos_token": "<|endoftext|>"}, "generation_config.json": {"eos_token_id": 5},
    }
    for name, payload in payloads.items():
        (directory / name).write_text(json.dumps(payload), encoding="utf-8")
    source = {
        "file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "size": path.stat().st_size, "tokenizer_revision": "b" * 40,
        "tokenizer_source_repo": "test/olmoe", "tokenizer_files": [
            {"file": name, "sha256": hashlib.sha256((directory / name).read_bytes()).hexdigest()}
            for name in payloads
        ],
    }
    manifest_path = tmp_path / "download-manifest.json"
    manifest_path.write_text(json.dumps(source), encoding="utf-8")
    store = SimpleNamespace(
        path=path,
        manifest=SimpleNamespace(sha256=source["sha256"], file_size=source["size"], vocab_size=len(tokens), eos_ids=(5,)),
        metadata={"tokenizer.ggml.tokens": tokens, "tokenizer.ggml.token_type": [1, 1, 1, 1, 1, 3, 5],
                  "tokenizer.ggml.merges": ["a b", "ab c"]},
    )
    tokenizer = SimpleNamespace(
        get_vocab=lambda: dict(vocab), eos_token_id=5,
        backend_tokenizer=SimpleNamespace(to_str=lambda: json.dumps(loaded)),
    )
    return SimpleNamespace(store=store, tokenizer=tokenizer, directory=directory, vocab=vocab,
                           raw=raw, loaded=loaded, source=source, manifest_path=manifest_path)


def test_tokenizer_validates_hashes_all_ids_padding_and_merge_formats(tokenizer_assets):
    assets = tokenizer_assets
    receipt = validate_tokenizer_sidecar(assets.store, assets.tokenizer, assets.directory)
    assert receipt["verified"] and receipt["merges_verified"]
    assert receipt["tokenizer_vocab_size"] == 6 and receipt["gguf_vocab_size"] == 7
    assert receipt["gguf_padding_ids"] == [6]
    assert receipt["merge_count"] == 2
    assert len(receipt["verified_files"]) == 5
    assert receipt["tokenizer_revision"] == "b" * 40
    # Role markers need not have individual vocab entries or encode to one token.
    assert "<|system|>" not in assets.vocab


def test_tokenizer_rejects_modified_sidecar_bytes(tokenizer_assets):
    assets = tokenizer_assets
    with (assets.directory / "tokenizer_config.json").open("a", encoding="utf-8") as target:
        target.write(" ")
    with pytest.raises(ValueError, match="Tokenizer SHA256 mismatch: tokenizer_config.json"):
        validate_tokenizer_sidecar(assets.store, assets.tokenizer, assets.directory)


@pytest.mark.parametrize("mutation,match", [
    ("wrong_gguf", "does not match the loaded GGUF"),
    ("missing_asset", "omits required assets"),
    ("unsafe_filename", "safe basenames"),
    ("swapped_ids", "vocabulary mismatch"),
    ("missing_live_id", "non-padding GGUF vocabulary ID 4"),
    ("normal_pad_name", "non-padding GGUF vocabulary ID 6"),
    ("ordered_merges", "ordered BPE merges disagree"),
    ("loaded_merges", "verified tokenizer.json"),
    ("missing_gguf_merges", "GGUF is missing BPE merges"),
    ("eos_id", "EOS ID disagrees"),
])
def test_tokenizer_rejects_inconsistent_assets(tokenizer_assets, mutation, match):
    assets = tokenizer_assets
    if mutation == "wrong_gguf":
        assets.source["sha256"] = "0" * 64
    elif mutation == "missing_asset":
        assets.source["tokenizer_files"] = [entry for entry in assets.source["tokenizer_files"]
                                             if entry["file"] != "special_tokens_map.json"]
    elif mutation == "unsafe_filename":
        assets.source["tokenizer_files"][0]["file"] = "../outside.json"
    elif mutation == "swapped_ids":
        assets.vocab["a"], assets.vocab["b"] = 1, 0
    elif mutation == "missing_live_id":
        del assets.vocab["abc"]
    elif mutation == "normal_pad_name":
        assets.store.metadata["tokenizer.ggml.token_type"][-1] = 1
    elif mutation == "ordered_merges":
        assets.store.metadata["tokenizer.ggml.merges"].reverse()
    elif mutation == "loaded_merges":
        assets.loaded["model"]["merges"].reverse()
    elif mutation == "missing_gguf_merges":
        del assets.store.metadata["tokenizer.ggml.merges"]
    elif mutation == "eos_id":
        assets.tokenizer.eos_token_id = 4
    assets.manifest_path.write_text(json.dumps(assets.source), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        validate_tokenizer_sidecar(assets.store, assets.tokenizer, assets.directory)


def test_tokenizer_allows_exact_padding_placeholders_without_types(tokenizer_assets):
    assets = tokenizer_assets
    del assets.store.metadata["tokenizer.ggml.token_type"]
    assert validate_tokenizer_sidecar(assets.store, assets.tokenizer, assets.directory)["gguf_padding_ids"] == [6]
    assets.store.metadata["tokenizer.ggml.tokens"][-1] = "live_token"
    with pytest.raises(ValueError, match="non-padding"):
        validate_tokenizer_sidecar(assets.store, assets.tokenizer, assets.directory)
