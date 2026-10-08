"""Download a pinned public GGUF and tokenizer assets from a local model catalog."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import sys
import re
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
REPO = 'bartowski/OLMoE-1B-7B-0924-Instruct-GGUF'
REVISION = '7448e4317d367a3d6838fe367fe996758da6fc6e'
FILE = 'OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf'
SHA256 = '3bd9ec48045f526508956ef663c5c11dbb3ef791a06f4e10a6be88379c40e1fe'
SIZE = 4213513024
TOKENIZER_REPO = 'allenai/OLMoE-1B-7B-0924-Instruct'
TOKENIZER_REVISION = '7f1c97f440f06ce36705e4f2b843edb5925f4498'
TOKENIZER_SHA256 = {
    'config.json': '42ea6f5fe31e9243290ba3c348a4ad615b88a6fbc6e10544e21a87b6dff5da6c',
    'tokenizer.json': 'b1fb1517c84c6d516ff43adcebe7a1986ce7ed3e2533dc2c22b40337d2d24167',
    'tokenizer_config.json': 'd3079f9c26a02fd28ee8d9bdfea4e96da7f5e803e06707ec8d1511acaaac7864',
    'special_tokens_map.json': 'cf22141a130514760f6280166b8d1c9a56610578188aad0790eb6eaf6ea1eb08',
    'generation_config.json': '77cf3f0caaa5e6d6972d910c70ca03f64fc47eccb4374082bdc8fc7b2c524a45',
}
MODEL_DIR = ROOT / 'models/allenai/OLMoE-1B-7B-0924-Instruct/quantized/bartowski/Q4_K_M'
TOKENIZER_DIR = MODEL_DIR / 'tokenizer'

def request(url: str, headers: dict | None = None):
    return urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'LayerFerry/0.1.0', **(headers or {})}), timeout=60)

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def download(url: str, target: Path, expected_size: int | None = None, expected_hash: str | None = None) -> None:
    if expected_hash is None:
        raise ValueError('A pinned SHA256 is required for every downloaded or existing file')
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and (expected_size is None or target.stat().st_size == expected_size) and sha256(target) == expected_hash:
        print(f'Already verified: {target.name}', flush=True)
        return
    part = target.with_name(target.name + '.part')
    for attempt in range(1, 7):
        offset = part.stat().st_size if part.exists() else 0
        try:
            if expected_size is not None and offset == expected_size:
                break
            response = request(url, {'Range': f'bytes={offset}-'} if offset else None)
            status = response.status
            if offset and status != 206:
                raise RuntimeError('Server did not honor resume Range; preserving partial file')
            if status == 206:
                actual_range = response.headers.get('Content-Range', '')
                if not actual_range.startswith(f'bytes {offset}-'):
                    raise RuntimeError(f'Unexpected range: {actual_range}')
            written = offset
            progress = written
            with response, part.open('ab' if offset else 'wb') as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
                    written += len(chunk)
                    if written - progress >= 128 * 1024 * 1024:
                        print(f'{target.name}: {written / 1024**3:.2f} GiB' + (f' / {expected_size / 1024**3:.2f}' if expected_size else ''), flush=True)
                        progress = written
            if expected_size is not None and written != expected_size:
                raise RuntimeError(f'Wrong download size: {written}, expected {expected_size}')
            break
        except (OSError, urllib.error.URLError, RuntimeError) as error:
            print(f'Download attempt {attempt}: {error}', flush=True)
            if attempt == 6:
                raise
            time.sleep(min(attempt * 2, 10))
    if expected_size is not None and part.stat().st_size != expected_size:
        raise RuntimeError('Incomplete download')
    actual_hash = sha256(part)
    if actual_hash != expected_hash:
        raise RuntimeError(f'SHA256 mismatch: {actual_hash}; preserving file for inspection')
    os.replace(part, target)
    print(f'Verified {target.name}: {actual_hash}', flush=True)

def load_catalog(catalog_id: str) -> dict:
    if not isinstance(catalog_id, str) or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", catalog_id):
        raise ValueError("Catalog ID must be a safe lowercase identifier")
    path = ROOT / "configs/model-catalog" / (catalog_id + ".json")
    catalog = json.loads(path.read_text(encoding="utf-8"))
    if catalog.get("id") != catalog_id:
        raise ValueError("Catalog ID does not match its file")
    for key in ("revision", "tokenizer_revision"):
        if not re.fullmatch(r"[0-9a-f]{40}", catalog.get(key, "")):
            raise ValueError("Catalog requires pinned revision hashes")
    for key in ("source_repo", "tokenizer_source_repo"):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", catalog.get(key, "")):
            raise ValueError("Invalid catalog repository")
    filename = catalog.get("file", "")
    if not filename or Path(filename).name != filename or any(c in filename for c in "/\\:"):
        raise ValueError("Catalog model file must be a safe basename")
    model_dir = catalog.get("model_dir", "")
    if (not isinstance(model_dir, str) or not model_dir.startswith("models/")
            or "\\" in model_dir or ":" in model_dir or ".." in Path(model_dir).parts
            or not (ROOT / model_dir).resolve().is_relative_to((ROOT / "models").resolve())):
        raise ValueError("Catalog model directory must stay inside project models")
    if type(catalog.get("size")) is not int or catalog["size"] < 1:
        raise ValueError("Catalog file size must be positive")
    hashes = [catalog.get("sha256", "")]
    if "files" in catalog:
        files = catalog["files"]
        if not isinstance(files, list) or not 1 <= len(files) <= 64:
            raise ValueError("Catalog shard list must contain 1..64 files")
        names = set()
        for entry in files:
            if not isinstance(entry, dict):
                raise ValueError("Invalid catalog shard")
            name, remote = entry.get("file", ""), entry.get("remote", "")
            if (not name or name in {".", ".."} or any(c in name for c in "/\\:") or name in names
                    or not isinstance(remote, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*", remote)
                    or any(part in {".", ".."} for part in remote.split("/")) or remote.split("/")[-1] != name):
                raise ValueError("Catalog shard paths must be unique safe relative paths")
            if type(entry.get("size")) is not int or entry["size"] < 1:
                raise ValueError("Catalog shard size must be positive")
            names.add(name)
            hashes.append(entry.get("sha256", ""))
        if any(files[0].get(k) != catalog.get(k) for k in ("file", "size", "sha256")):
            raise ValueError("Catalog first shard must match the primary file")
    tokenizer_files = catalog.get("tokenizer_files")
    if not isinstance(tokenizer_files, dict) or not tokenizer_files:
        raise ValueError("Catalog requires tokenizer file hashes")
    for filename, digest in tokenizer_files.items():
        if not filename or filename in {".", ".."} or any(c in filename for c in "/\\:"):
            raise ValueError("Tokenizer file must be a safe basename")
        hashes.append(digest)
    if any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value) for value in hashes):
        raise ValueError("Catalog requires pinned SHA256 digests")
    return catalog

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="olmoe-q4km", help="ID in configs/model-catalog")
    args = parser.parse_args([] if argv is None else argv)
    catalog = load_catalog(args.model)
    # Retain the public OLMoE constants and override points used by earlier scripts.
    model_dir = MODEL_DIR if args.model == "olmoe-q4km" else ROOT / catalog["model_dir"]
    tokenizer_dir = TOKENIZER_DIR if args.model == "olmoe-q4km" else model_dir / "tokenizer"
    repo, revision, filename = catalog["source_repo"], catalog["revision"], catalog["file"]
    model_files = catalog.get("files") or [{"file": filename, "remote": filename,
                                           "size": catalog["size"], "sha256": catalog["sha256"]}]
    for entry in model_files:
        download(f'https://huggingface.co/{repo}/resolve/{revision}/{entry["remote"]}?download=true',
                 model_dir / entry["file"], entry["size"], entry["sha256"])
    sidecars = []
    for filename, expected_hash in catalog["tokenizer_files"].items():
        download(f'https://huggingface.co/{catalog["tokenizer_source_repo"]}/resolve/{catalog["tokenizer_revision"]}/{filename}',
                 tokenizer_dir / filename, expected_hash=expected_hash)
        sidecars.append({"file": filename, "sha256": expected_hash})
    manifest = {key: catalog[key] for key in ("source_repo", "revision", "file", "sha256", "size",
                                             "tokenizer_source_repo", "tokenizer_revision")}
    manifest.update(verified=True, tokenizer_files=sidecars)
    if "files" in catalog:
        manifest.update(files=model_files, total_size=sum(entry["size"] for entry in model_files),
                        all_sha256_verified=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    target = model_dir / "download-manifest.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(target)
    print(json.dumps(manifest, indent=2), flush=True)

if __name__ == "__main__":
    main(sys.argv[1:])
