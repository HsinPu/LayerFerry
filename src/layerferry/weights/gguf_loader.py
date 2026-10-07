"""Read and validate the supported OLMoE GGUF v3 layout."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import gguf

from .types import ModelManifest, QUANT_LAYOUTS, packed_nbytes


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_gguf(path: Path, expected_sha256: str | None = None) -> tuple[Any, dict[str, Any], ModelManifest]:
    file_size = path.stat().st_size
    with path.open("rb") as source:
        header = source.read(24)
    if len(header) != 24 or header[:4] != b"GGUF":
        raise ValueError("Invalid or truncated GGUF header")
    if int.from_bytes(header[4:8], "little") != 3:
        raise ValueError("Only little-endian GGUF version 3 is supported")
    sha256 = sha256_file(path)
    if expected_sha256 is not None:
        if len(expected_sha256) != 64 or any(c not in "0123456789abcdefABCDEF" for c in expected_sha256):
            raise ValueError("expected_sha256 must be a 64-character hex digest")
        if sha256 != expected_sha256.lower():
            raise ValueError(f"GGUF SHA256 mismatch: expected {expected_sha256.lower()}, got {sha256}")
    # A claimed source revision is usable only when its sidecar binds to these
    # exact locally verified bytes. A manual GGUF without a sidecar stays unknown.
    revision = source_repo = None
    source_path = path.parent / "download-manifest.json"
    if source_path.is_file():
        try:
            source = json.loads(source_path.read_text(encoding="utf-8"))
        except (ValueError, UnicodeError) as exc:
            raise ValueError("Invalid GGUF source sidecar JSON") from exc
        if (not isinstance(source, dict) or source.get("file") != path.name
                or source.get("sha256") != sha256 or source.get("size") != file_size):
            raise ValueError("GGUF source sidecar does not match the verified file/hash/size")
        revision, source_repo = source.get("revision"), source.get("source_repo")
        if revision is not None and (not isinstance(revision, str) or len(revision) != 40
                                     or any(c not in "0123456789abcdefABCDEF" for c in revision)):
            raise ValueError("GGUF source revision must be a pinned 40-character commit hash")
        if source_repo is not None and (not isinstance(source_repo, str) or not source_repo):
            raise ValueError("Invalid GGUF source_repo")
    try:
        reader = gguf.GGUFReader(path, mode="r")
    except (ValueError, IndexError, OverflowError, KeyError) as exc:
        raise ValueError(f"Invalid GGUF structure: {exc}") from exc
    if reader.endianess != gguf.GGUFEndian.LITTLE:
        raise ValueError("Only little-endian GGUF is supported")
    metadata = {key: field.contents() for key, field in reader.fields.items()}
    if metadata.get("general.architecture") != "olmoe":
        raise ValueError(f"Unsupported GGUF architecture: {metadata.get('general.architecture')!r}")

    def positive_int(key: str) -> int:
        value = metadata.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"Missing or invalid positive integer metadata: {key}")
        return value

    def positive_float(key: str, default: float | None = None) -> float:
        value = metadata.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Missing or invalid positive numeric metadata: {key}")
        return float(value)

    n_layers = positive_int("olmoe.block_count")
    n_experts = positive_int("olmoe.expert_count")
    n_experts_used = positive_int("olmoe.expert_used_count")
    n_embd = positive_int("olmoe.embedding_length")
    n_ff = positive_int("olmoe.feed_forward_length")
    n_heads = positive_int("olmoe.attention.head_count")
    n_kv_heads = positive_int("olmoe.attention.head_count_kv")
    n_ctx = positive_int("olmoe.context_length")
    if n_experts_used > n_experts or n_embd % n_heads or n_heads % n_kv_heads:
        raise ValueError("Inconsistent OLMoE expert or attention dimensions")
    tokens = metadata.get("tokenizer.ggml.tokens")
    if not isinstance(tokens, list) or not tokens:
        raise ValueError("GGUF tokenizer.ggml.tokens is required to verify vocabulary size")
    vocab_size = len(tokens)
    eos = metadata.get("tokenizer.ggml.eos_token_id")
    eos_ids = tuple(eos) if isinstance(eos, list) else (eos,)
    if not eos_ids or any(type(token) is not int or token < 0 or token >= vocab_size for token in eos_ids):
        raise ValueError("Missing or invalid tokenizer.ggml.eos_token_id")

    alignment = reader.alignment
    if alignment <= 0 or alignment & (alignment - 1):
        raise ValueError("GGUF tensor alignment must be a positive power of two")
    kv_embd = n_embd // n_heads * n_kv_heads
    expected = {
        "token_embd.weight": (vocab_size, n_embd),
        "output_norm.weight": (n_embd,),
        "output.weight": (vocab_size, n_embd),
    }
    for layer in range(n_layers):
        prefix = f"blk.{layer}."
        expected.update({
            prefix + "attn_norm.weight": (n_embd,),
            prefix + "attn_q.weight": (n_embd, n_embd),
            prefix + "attn_k.weight": (kv_embd, n_embd),
            prefix + "attn_v.weight": (kv_embd, n_embd),
            prefix + "attn_output.weight": (n_embd, n_embd),
            prefix + "attn_q_norm.weight": (n_embd,),
            prefix + "attn_k_norm.weight": (kv_embd,),
            prefix + "ffn_norm.weight": (n_embd,),
            prefix + "ffn_gate_inp.weight": (n_experts, n_embd),
            prefix + "ffn_gate_exps.weight": (n_experts, n_ff, n_embd),
            prefix + "ffn_up_exps.weight": (n_experts, n_ff, n_embd),
            prefix + "ffn_down_exps.weight": (n_experts, n_embd, n_ff),
        })
    names = {tensor.name for tensor in reader.tensors}
    missing = set(expected) - names
    unexpected = names - set(expected)
    if missing or unexpected:
        raise ValueError(f"Unsupported OLMoE tensor layout: missing={sorted(missing)}, unexpected={sorted(unexpected)}")
    tensor_info: list[dict[str, Any]] = []
    intervals: list[tuple[int, int, str]] = []
    quant_types: set[str] = set()
    for tensor in reader.tensors:
        quant_type = tensor.tensor_type.name
        if quant_type not in QUANT_LAYOUTS:
            raise ValueError(f"{tensor.name}: unsupported GGML tensor type {quant_type}")
        shape = tuple(int(dim) for dim in reversed(tensor.shape.tolist()))
        if shape != expected[tensor.name]:
            raise ValueError(f"{tensor.name}: expected Torch shape {expected[tensor.name]}, got {shape}")
        nbytes = packed_nbytes(shape, quant_type)
        offset = int(tensor.data_offset)
        if offset < reader.data_offset or (offset - reader.data_offset) % alignment:
            raise ValueError(f"{tensor.name}: invalid tensor offset/alignment")
        if nbytes != tensor.n_bytes or tensor.data.nbytes != nbytes or offset + nbytes > file_size:
            raise ValueError(f"{tensor.name}: tensor exceeds file bounds or has incorrect byte size")
        intervals.append((offset, offset + nbytes, tensor.name))
        quant_types.add(quant_type)
        block_size, type_size = QUANT_LAYOUTS[quant_type]
        info = {
            "name": tensor.name, "ggml_shape": tensor.shape.tolist(), "shape": shape,
            "quant_type": quant_type, "block_size": block_size, "type_size": type_size,
            "data_offset": offset, "nbytes": nbytes,
        }
        if "_exps.weight" in tensor.name:
            expert_bytes = packed_nbytes(shape[1:], quant_type)
            if expert_bytes * n_experts != nbytes:
                raise ValueError(f"{tensor.name}: invalid expert byte stride")
            info["expert_slices"] = tuple({
                "expert_id": expert, "data_offset": offset + expert * expert_bytes,
                "nbytes": expert_bytes, "shape": shape[1:],
            } for expert in range(n_experts))
        tensor_info.append(info)
    intervals.sort()
    if any(previous[1] > current[0] for previous, current in zip(intervals, intervals[1:])):
        raise ValueError("Overlapping GGUF tensor byte ranges")
    manifest = ModelManifest(
        architecture="olmoe", n_layers=n_layers, n_experts=n_experts, n_experts_used=n_experts_used,
        n_embd=n_embd, n_ff=n_ff, n_heads=n_heads, n_kv_heads=n_kv_heads, n_ctx=n_ctx,
        rope_base=positive_float("olmoe.rope.freq_base", 10000.0),
        rms_eps=positive_float("olmoe.attention.layer_norm_rms_epsilon"),
        vocab_size=vocab_size, eos_ids=eos_ids, quantization_types=tuple(sorted(quant_types)),
        sha256=sha256, file_size=file_size, revision=revision, source_repo=source_repo,
        tensors=tuple(tensor_info),
    )
    return reader, metadata, manifest
