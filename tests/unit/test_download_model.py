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


def test_default_download_is_flash_and_binds_all_pinned_assets(downloader, tmp_path, monkeypatch):
    catalog = downloader.load_catalog("qwen38-flash-next-gsq-q2")
    calls = []
    monkeypatch.setattr(downloader, "ROOT", tmp_path)
    monkeypatch.setattr(downloader, "load_catalog", lambda name: catalog if name == catalog["id"] else pytest.fail(name))
    monkeypatch.setattr(downloader, "download", lambda *args, **kwargs: calls.append((args, kwargs)))
    monkeypatch.setattr(downloader, "request", lambda *args, **kwargs: pytest.fail("No remote revision discovery"))
    downloader.main()
    assert len(calls) == 2 + len(catalog["tokenizer_files"])
    assert all("/resolve/ed59f92082b1e93c0e96d60a8b11aab089b52f09/Q2_0/" in c[0][0] for c in calls[:2])
    directory = tmp_path / catalog["model_dir"]
    for call, (name, digest) in zip(calls[2:], catalog["tokenizer_files"].items()):
        assert call[0] == (f"https://huggingface.co/Qwen/Qwen3.8-Flash-Next/resolve/{catalog['tokenizer_revision']}/{name}",
                           directory / "tokenizer" / name)
        assert call[1] == {"expected_hash": digest}
    receipt = json.loads((directory / "download-manifest.json").read_text())
    assert receipt["all_sha256_verified"] and receipt["files"] == catalog["files"]


@pytest.mark.parametrize("name", ["olmoe-q4km", "qwen3-30b-a3b-q4km"])
def test_legacy_download_is_rejected_before_network_or_file_write(downloader, tmp_path, monkeypatch, name):
    monkeypatch.setattr(downloader, "ROOT", tmp_path)
    monkeypatch.setattr(downloader, "download", lambda *a, **k: pytest.fail("Unsupported download must not run"))
    with pytest.raises(ValueError, match="only Qwen3.8-Flash-Next"):
        downloader.load_catalog(name)
    with pytest.raises(SystemExit): downloader.main(["--model", name])
    assert not list(tmp_path.iterdir())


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
