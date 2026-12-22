"""Build and inspect the minimal Windows x64 CPU zip. Never stage a model."""

import argparse
import hashlib
import io
import json
import os
import re
import subprocess
import zipfile
from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parents[1]
TARGET = "x86_64-pc-windows-msvc"
EXE = "layerferry.exe"
MARKER = "layerferry.portable"
FILES = (EXE, MARKER, "README.txt")
TAG = b"layerferry-portable-v1\n"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def scan(data):
    # Only interpret actual UTF-16LE ASCII runs, not every other byte in URLs.
    wide = b"\n".join(m[::2] for m in re.findall(rb"(?:[\x20-\x7e]\x00){3,}", data))
    for stream in (data, wide):
        require(not re.search(rb"[A-Za-z]:[\\/](?!/)", stream), "local drive path in payload")
        for key in (
            b"LF_HEAD_STREAM",
            b"LFROW:",
            b"LF_PLE_STREAM",
            b"LF_Y11_LONG",
            b"lf-k04-",
            b"lf-test-",
            b"lf-k02-",
            b"\\Users\\",
            b"/Users/",
        ):
            require(key.lower() not in stream.lower(), "private path or test probe in payload")


def members(names):
    require(sorted(names) == sorted(FILES), "unexpected archive members")


def index_paths(paths):
    required = {"Cargo.toml", "Cargo.lock", "src/main.rs", "src/lib.rs", "rust-toolchain.toml"}
    require(required.issubset(paths), "missing indexed source files")
    for name in paths:
        parts = name.lower().split("/")
        require(
            not set(parts) & {"models", "target", ".local", "runs", "evidence", ".venv", "__pycache__"},
            "local directory in index",
        )
        require(not any(part.startswith(".env") for part in parts), "local configuration in index")
        require(
            Path(name).suffix.lower() in {".md", ".rs", ".py", ".ps1", ".txt", ".toml", ".lock", ".csv"}
            or name in {".gitignore", ".gitattributes", "tests/reference/offline_sources.json"},
            "unexpected indexed file type",
        )


def imports(text):
    dlls = sorted({x.strip().lower() for x in text.splitlines() if x.strip().lower().endswith(".dll")})
    require("kernel32.dll" in dlls, "missing PE imports")
    for name in dlls:
        require(
            name
            in {
                "kernel32.dll",
                "ntdll.dll",
                "advapi32.dll",
                "userenv.dll",
                "ws2_32.dll",
                "bcrypt.dll",
                "user32.dll",
                "shell32.dll",
                "ole32.dll",
            }
            or re.fullmatch(r"api-ms-win-(core|crt)-[a-z0-9-]+\.dll", name),
            "unreviewed import: " + name,
        )
    return dlls


def command(*args, env=None):
    return subprocess.check_output(args, cwd=ROOT, env=env, timeout=400)


def build():
    env = os.environ.copy()
    # Restrict flags to this build. No global cargo configuration or PATH changes.
    flags = ["-Ctarget-feature=+crt-static", "-Cstrip=symbols"]
    for path, label in [
        (ROOT, "project"),
        (Path(env["CARGO_HOME"]).resolve(), "deps"),
        (Path(env["RUSTUP_HOME"]).resolve(), "toolchain"),
    ]:
        flags.append(f"--remap-path-prefix={path}={label}")
    env["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join(flags)
    command(
        "cargo",
        "build",
        "--release",
        "--frozen",
        "--no-default-features",
        "--bin",
        "layerferry",
        "--target",
        TARGET,
        "--target-dir",
        "target/cpu",
        env=env,
    )
    return ROOT / "target/cpu" / TARGET / "release" / EXE


def pack(data):
    members(data.keys())
    require(data[MARKER] == TAG, "incorrect marker")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name in FILES:
            scan(data[name])
            entry = zipfile.ZipInfo(name)
            entry.create_system = 0
            z.writestr(entry, data[name], compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return buf.getvalue()


def validate(raw, expected):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        members(z.namelist())
        members(expected.keys())
        require(not z.comment, "archive comment")
        for info in z.infolist():
            require(
                not info.extra and not info.comment and info.file_size == len(expected[info.filename]),
                "unexpected metadata",
            )
            require(z.read(info) == expected[info.filename], "payload mismatch")
    # Reject appended data, alternate attributes and hidden local header fields.
    require(raw == pack(expected), "unrecognized archive encoding")


def main(out):
    require(
        out.is_absolute() and not out.resolve().is_relative_to(ROOT) and not out.exists(),
        "fresh external output required",
    )
    out.mkdir()
    version = tomllib.loads((ROOT / "Cargo.toml").read_text("utf8"))["package"]["version"]
    raw_index = command("git", "ls-files", "-z")
    paths = raw_index.decode().rstrip("\0").split("\0")
    index_paths(paths)
    tree = command(
        "cargo", "tree", "--frozen", "--target", TARGET, "--no-default-features", "-e", "features"
    )
    require(
        b"layerferry v" in tree
        and not re.search(rb"(?i)cuda|ggml|torch|llama|onnx|tensorrt|python", tree),
        "unexpected CPU dependency",
    )
    exe = build()
    binary = exe.read_bytes()
    scan(binary)
    require(
        command(str(exe), "--version").decode().strip() == "layerferry " + version, "version mismatch"
    )
    dump = command("dumpbin.exe", "/dependents", str(exe))
    dlls = imports(dump.decode("ascii", "replace"))
    data = {
        EXE: binary,
        MARKER: TAG,
        "README.txt": (ROOT / "docs/portable.txt")
        .read_text("utf8")
        .replace("@VERSION@", version)
        .replace("\n", "\r\n")
        .encode("utf-8-sig"),
    }
    raw = pack(data)
    validate(raw, data)
    require(
        command("git", "ls-files", "-z") == raw_index and exe.read_bytes() == binary,
        "build inputs changed",
    )
    archive = out / f"LayerFerry-{version}-windows-x64-cpu.zip"
    with archive.open("xb") as f:
        f.write(raw)
    validate(archive.read_bytes(), data)
    report = {
        "version": version,
        "target": TARGET,
        "zip": archive.name,
        "sha256": sha(raw),
        "files": {k: sha(v) for k, v in data.items()},
        "index_count": len(paths),
        "index_sha256": sha(raw_index),
        "imports": dlls,
        "gpu": "not enabled",
        "tree_sha256": sha(tree),
    }
    for key, blob in [
        ("index.nul", raw_index),
        ("cargo-tree.txt", tree),
        ("imports.txt", dump),
        ("report.json", json.dumps(report, indent=2).encode()),
    ]:
        with (out / key).open("xb") as f:
            f.write(blob)
    print(archive.name, sha(raw))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    main(p.parse_args().out)
