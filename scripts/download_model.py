"""Download the pinned public OLMoE GGUF and small official tokenizer sidecars."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import time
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

def main() -> None:
    download(f'https://huggingface.co/{REPO}/resolve/{REVISION}/{FILE}?download=true', MODEL_DIR / FILE, SIZE, SHA256)
    sidecars = []
    for filename, expected_hash in TOKENIZER_SHA256.items():
        download(f'https://huggingface.co/{TOKENIZER_REPO}/resolve/{TOKENIZER_REVISION}/{filename}',
                 TOKENIZER_DIR / filename, expected_hash=expected_hash)
        sidecars.append({'file': filename, 'sha256': expected_hash})
    manifest = {'source_repo': REPO, 'revision': REVISION, 'file': FILE, 'sha256': SHA256, 'size': SIZE, 'verified': True, 'tokenizer_source_repo': TOKENIZER_REPO, 'tokenizer_revision': TOKENIZER_REVISION, 'tokenizer_files': sidecars}
    (MODEL_DIR / 'download-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(manifest, indent=2), flush=True)

if __name__ == '__main__':
    main()
