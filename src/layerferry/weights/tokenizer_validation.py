"""Validate local tokenizer assets against the loaded GGUF identity and adapter policy."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .gguf_loader import sha256_file

if TYPE_CHECKING:
    from .store import GGUFModelStore


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeError) as exc:
        raise ValueError(f"Unable to read valid {label} JSON: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} JSON must be an object")
    return value


def _normalize_merges(values: Any, label: str) -> list[str]:
    if not isinstance(values, list):
        raise ValueError(f"{label} BPE merges must be an ordered list")
    result = []
    for merge in values:
        # tokenizers serializes older string rules as pairs in newer releases.
        if isinstance(merge, str):
            if len(merge.split(" ")) != 2 or any(not piece for piece in merge.split(" ")):
                raise ValueError(f"Invalid {label} BPE merge rule")
            result.append(merge)
        elif isinstance(merge, list) and len(merge) == 2 and all(isinstance(piece, str) and piece for piece in merge):
            result.append(" ".join(merge))
        else:
            raise ValueError(f"Invalid {label} BPE merge rule")
    return result


def validate_tokenizer_sidecar(store: GGUFModelStore, tokenizer: Any,
                               tokenizer_dir: str | Path, *,
                               required_files: frozenset[str] | None = None) -> dict[str, Any]:
    """Verify source hashes, complete vocabulary IDs and ordered BPE merges.

    Call after loading the fast tokenizer and before accepting any requests.
    The tokenizer must provide get_vocab() and backend_tokenizer.to_str().
    Role markers may encode to multiple tokens. Only declared UNUSED GGUF
    entries (or exact exporter [PAD<id>] placeholders) may be absent from HF.
    Returns a JSON-serializable validation receipt; any disagreement raises
    ValueError. Does not alter the tokenizer, store or source files.
    """
    directory = Path(tokenizer_dir).resolve()
    manifest_path = store.path.parent / "download-manifest.json"
    source = _read_json(manifest_path, "download manifest")
    shards = getattr(store.manifest, "shards", ())
    if shards:
        files = source.get("files")
        if not isinstance(files, list) or any(not isinstance(entry, dict) for entry in files):
            raise ValueError("Tokenizer download manifest requires a valid complete shard list")
        claims = [{k: entry.get(k) for k in ("file", "size", "sha256")}
                  for entry in files]
        matches = claims == list(shards) and source.get("total_size") == store.manifest.file_size
    else:
        matches = (source.get("file") == store.path.name and source.get("sha256") == store.manifest.sha256
                   and source.get("size") == store.manifest.file_size)
    if not matches:
        raise ValueError("Tokenizer download manifest does not match the loaded GGUF file/hash/size")
    entries = source.get("tokenizer_files")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Download manifest requires tokenizer_files with SHA256 digests")
    verified_files = []
    filenames: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Invalid tokenizer_files entry")
        name, expected = entry.get("file"), entry.get("sha256")
        if (not isinstance(name, str) or not name or name in {".", ".."}
                or "/" in name or "\\" in name or ":" in name or name in filenames):
            raise ValueError("Tokenizer manifest filenames must be unique safe basenames")
        if (not isinstance(expected, str) or len(expected) != 64
                or any(character not in "0123456789abcdefABCDEF" for character in expected)):
            raise ValueError(f"Invalid tokenizer file SHA256 digest: {name}")
        path = directory / name
        if path.resolve().parent != directory or not path.is_file():
            raise ValueError(f"Tokenizer file is missing or outside its directory: {name}")
        actual = sha256_file(path)
        if actual != expected.lower():
            raise ValueError(f"Tokenizer SHA256 mismatch: {name}")
        filenames.add(name)
        verified_files.append({"file": name, "sha256": actual, "size": path.stat().st_size})
    required = ({"config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"}
                if required_files is None else required_files)
    missing = required - filenames
    if missing:
        raise ValueError(f"Tokenizer download manifest omits required assets: {sorted(missing)}")

    tokens = store.metadata.get("tokenizer.ggml.tokens")
    if not isinstance(tokens, list) or len(tokens) != store.manifest.vocab_size:
        raise ValueError("GGUF tokenizer vocabulary metadata is inconsistent")
    if any(not isinstance(token, str) for token in tokens):
        raise ValueError("GGUF tokenizer vocabulary must contain strings")
    vocab = tokenizer.get_vocab()
    if not isinstance(vocab, dict) or not vocab:
        raise ValueError("Tokenizer get_vocab() must return a nonempty token-to-ID mapping")
    ids: set[int] = set()
    for token, token_id in vocab.items():
        if not isinstance(token, str) or type(token_id) is not int or not 0 <= token_id < len(tokens):
            raise ValueError("Tokenizer contains an invalid or out-of-range vocabulary ID")
        if token_id in ids:
            raise ValueError(f"Tokenizer vocabulary aliases duplicate ID {token_id}")
        if tokens[token_id] != token:
            raise ValueError(f"Tokenizer/GGUF vocabulary mismatch at ID {token_id}")
        ids.add(token_id)
    token_types = store.metadata.get("tokenizer.ggml.token_type")
    if token_types is not None and (not isinstance(token_types, list) or len(token_types) != len(tokens)):
        raise ValueError("GGUF tokenizer token_type metadata is inconsistent")
    padding_ids = []
    for token_id, token in enumerate(tokens):
        if token_id in ids:
            continue
        is_padding = token_types[token_id] == 5 if token_types is not None else token == f"[PAD{token_id}]"
        if not is_padding:
            raise ValueError(f"Tokenizer is missing a non-padding GGUF vocabulary ID {token_id}")
        padding_ids.append(token_id)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id not in store.manifest.eos_ids:
        raise ValueError("Tokenizer EOS ID disagrees with GGUF")

    raw = _read_json(directory / "tokenizer.json", "tokenizer")
    raw_model = raw.get("model")
    if not isinstance(raw_model, dict) or raw_model.get("type") != "BPE":
        raise ValueError("Only BPE tokenizer layouts are supported")
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None or not callable(getattr(backend, "to_str", None)):
        raise ValueError("Tokenizer validation requires the loaded fast tokenizer backend")
    try:
        loaded = json.loads(backend.to_str())
        loaded_model = loaded["model"]
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError("Unable to inspect the loaded tokenizer BPE backend") from exc
    if not isinstance(loaded_model, dict) or loaded_model.get("type") != "BPE":
        raise ValueError("Loaded tokenizer backend is not BPE")
    raw_merges = _normalize_merges(raw_model.get("merges", []), "sidecar")
    loaded_merges = _normalize_merges(loaded_model.get("merges", []), "loaded tokenizer")
    if loaded_merges != raw_merges:
        raise ValueError("Loaded tokenizer BPE merges disagree with the verified tokenizer.json")
    gguf_merges = store.metadata.get("tokenizer.ggml.merges")
    merges_verified = gguf_merges is not None
    if gguf_merges is None:
        if raw_merges:
            raise ValueError("GGUF is missing BPE merges required by the tokenizer")
    elif _normalize_merges(gguf_merges, "GGUF") != raw_merges:
        raise ValueError("Tokenizer/GGUF ordered BPE merges disagree")
    return {
        "verified": True, "download_manifest": str(manifest_path),
        "tokenizer_directory": str(directory), "verified_files": verified_files,
        "tokenizer_vocab_size": len(vocab), "gguf_vocab_size": len(tokens),
        "gguf_padding_ids": padding_ids, "merges_verified": merges_verified,
        "merge_count": len(raw_merges), "tokenizer_source_repo": source.get("tokenizer_source_repo"),
        "tokenizer_revision": source.get("tokenizer_revision"),
    }
