"""Downloads must bind all assets to the pinned revision and SHA256."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
from pathlib import Path

import pytest


@pytest.fixture
def downloader():
    path = Path(__file__).resolve().parents[2] / "scripts" / "download_model.py"
    spec = importlib.util.spec_from_file_location("layerferry_download_model", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Response(io.BytesIO):
    status = 200
    headers = {}


@pytest.mark.parametrize("with_size", [False, True])
def test_existing_same_size_wrong_hash_is_downloaded(downloader, tmp_path, monkeypatch, capsys, with_size):
    expected = b"new-tokenizer"
    existing = b"old-tokenizer"
    assert len(expected) == len(existing)
    target = tmp_path / "tokenizer.json"
    target.write_bytes(existing)
    requests = []

    def request(url, headers=None):
        requests.append((url, headers))
        return Response(expected)

    monkeypatch.setattr(downloader, "request", request)
    downloader.download("https://example.test/pinned/tokenizer.json", target,
                        len(expected) if with_size else None, hashlib.sha256(expected).hexdigest())
    assert requests == [("https://example.test/pinned/tokenizer.json", None)]
    assert target.read_bytes() == expected
    assert not target.with_name(target.name + ".part").exists()
    assert "Already verified" not in capsys.readouterr().out


def test_hash_verified_existing_file_needs_no_network(downloader, tmp_path, monkeypatch, capsys):
    content = b"verified official tokenizer"
    target = tmp_path / "tokenizer.json"
    target.write_bytes(content)

    def forbidden_request(*args, **kwargs):
        pytest.fail("A verified existing file must not use the network")

    monkeypatch.setattr(downloader, "request", forbidden_request)
    downloader.download("https://example.test/pinned/tokenizer.json", target,
                        expected_hash=hashlib.sha256(content).hexdigest())
    assert target.read_bytes() == content
    assert "Already verified: tokenizer.json" in capsys.readouterr().out


def test_wrong_download_hash_is_never_promoted(downloader, tmp_path, monkeypatch):
    expected = b"new-tokenizer"
    bad = b"old-tokenizer"
    target = tmp_path / "tokenizer.json"
    target.write_bytes(bad)
    monkeypatch.setattr(downloader, "request", lambda *args, **kwargs: Response(bad))
    with pytest.raises(RuntimeError, match="SHA256 mismatch"):
        downloader.download("https://example.test/pinned/tokenizer.json", target,
                            len(expected), hashlib.sha256(expected).hexdigest())
    assert target.read_bytes() == bad
    assert target.with_name(target.name + ".part").read_bytes() == bad


def test_download_without_pinned_hash_is_rejected(downloader, tmp_path):
    target = tmp_path / "tokenizer.json"
    target.write_bytes(b"same-sized file is insufficient proof")
    with pytest.raises(ValueError, match="SHA256"):
        downloader.download("https://example.test/pinned/tokenizer.json", target,
                            expected_size=target.stat().st_size)


def test_main_uses_only_pinned_urls_and_verified_hashes(downloader, tmp_path, monkeypatch):
    tokenizer_repo = "allenai/OLMoE-1B-7B-0924-Instruct"
    tokenizer_revision = "7f1c97f440f06ce36705e4f2b843edb5925f4498"
    tokenizer_hashes = {
        "config.json": "42ea6f5fe31e9243290ba3c348a4ad615b88a6fbc6e10544e21a87b6dff5da6c",
        "tokenizer.json": "b1fb1517c84c6d516ff43adcebe7a1986ce7ed3e2533dc2c22b40337d2d24167",
        "tokenizer_config.json": "d3079f9c26a02fd28ee8d9bdfea4e96da7f5e803e06707ec8d1511acaaac7864",
        "special_tokens_map.json": "cf22141a130514760f6280166b8d1c9a56610578188aad0790eb6eaf6ea1eb08",
        "generation_config.json": "77cf3f0caaa5e6d6972d910c70ca03f64fc47eccb4374082bdc8fc7b2c524a45",
    }
    calls = []
    monkeypatch.setattr(downloader, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(downloader, "TOKENIZER_DIR", tmp_path / "tokenizer")

    def download(url, target, expected_size=None, expected_hash=None):
        calls.append((url, target, expected_size, expected_hash))

    def forbidden_request(*args, **kwargs):
        pytest.fail("main must not discover a revision from the remote main branch")

    monkeypatch.setattr(downloader, "download", download)
    monkeypatch.setattr(downloader, "request", forbidden_request)
    downloader.main()
    assert calls[0] == (
        f"https://huggingface.co/{downloader.REPO}/resolve/{downloader.REVISION}/{downloader.FILE}?download=true",
        tmp_path / downloader.FILE, downloader.SIZE, downloader.SHA256,
    )
    assert calls[1:] == [
        (f"https://huggingface.co/{tokenizer_repo}/resolve/{tokenizer_revision}/{filename}",
         tmp_path / "tokenizer" / filename, None, digest)
        for filename, digest in tokenizer_hashes.items()
    ]
    manifest = json.loads((tmp_path / "download-manifest.json").read_text(encoding="utf-8"))
    assert manifest["tokenizer_source_repo"] == tokenizer_repo
    assert manifest["tokenizer_revision"] == tokenizer_revision
    assert manifest["tokenizer_files"] == [
        {"file": filename, "sha256": digest} for filename, digest in tokenizer_hashes.items()
    ]


def test_qwen_catalog_pins_all_assets(downloader):
    catalog = downloader.load_catalog("qwen3-30b-a3b-q4km")
    assert catalog["adapter"] == "qwen3moe" and catalog["size"] == 18556685824
    assert "special_tokens_map.json" not in catalog["tokenizer_files"]
    assert len(catalog["tokenizer_files"]) == 6
    assert catalog["revision"] == "e4d4bafdfb96a411a163846265362aceb0b9c63a"

@pytest.mark.parametrize("name", ["../qwen", "Qwen", "qwen/model", "", ".."])
def test_catalog_id_cannot_escape_directory(downloader, name):
    with pytest.raises(ValueError, match="safe lowercase"):
        downloader.load_catalog(name)


def test_flash_catalog_pins_both_shards_and_tokenizer(downloader):
    c=downloader.load_catalog("qwen38-flash-next-gsq-q2")
    assert c["adapter"]=="qwen4exp"
    assert len(c["files"])==2
    assert sum(f["size"] for f in c["files"])==66423878624
    assert all(f["remote"].startswith("Q2_0/") for f in c["files"])
    assert c["tokenizer_source_repo"]=="Qwen/Qwen3.8-Flash-Next"
    assert "chat_template.jinja" in c["tokenizer_files"]


def test_multi_shard_main_preserves_remote_paths_and_receipt(downloader,tmp_path,monkeypatch):
    catalog=downloader.load_catalog("qwen38-flash-next-gsq-q2")
    calls=[]
    monkeypatch.setattr(downloader,"ROOT",tmp_path)
    monkeypatch.setattr(downloader,"load_catalog",lambda _:catalog)
    monkeypatch.setattr(downloader,"download",lambda *a,**k:calls.append((a,k)))
    downloader.main(["--model",catalog["id"]])
    for i,entry in enumerate(catalog["files"]):
        assert "/resolve/"+catalog["revision"]+"/"+entry["remote"]+"?download=true" in calls[i][0][0]
        assert calls[i][0][2:]==(entry["size"],entry["sha256"])
    receipt=json.loads((tmp_path/catalog["model_dir"]/"download-manifest.json").read_text())
    assert receipt["files"]==catalog["files"]
    assert receipt["total_size"]==66423878624
