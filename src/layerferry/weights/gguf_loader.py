"""First-release entry point for complete Flash-Next GGUF weights."""
from __future__ import annotations
import hashlib
from pathlib import Path
from typing import Any
from .types import ModelManifest


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()



def read_gguf(path: Path, expected_sha256: str | None = None, *, adapter=None) -> tuple[Any, dict[str, Any], ModelManifest]:
    from layerferry.models.adapters.registry import get_adapter
    from .flash_loader import read_flash_gguf
    if adapter is not None:
        adapter = get_adapter(adapter.architecture)
    return read_flash_gguf(Path(path), expected_sha256, adapter=adapter)
