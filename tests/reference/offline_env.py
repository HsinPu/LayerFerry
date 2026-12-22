"""Y12: verify the external kit and bootstrap a clean offline Windows reference venv."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import runpy
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOCK = HERE / "requirements.lock"
MANIFEST = HERE / "offline_sources.json"
MODELING = "transformers/models/qwen4_moe/modeling_qwen4_moe.py"
MODEL_SHA = "9ff17dd92320b081b148e2352faa71d75ced1ae7f091bd5929bbba84869bc947"
REV = "810061e9e7a4f93ba6278e33b05e996a84d1a4e8"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def parse_lock(text):
    pins = {}
    for line in text.splitlines():
        if line.startswith("#") or not line:
            continue
        m = re.fullmatch(
            r"([a-z0-9]+(?:-[a-z0-9]+)*)==([0-9][a-z0-9.+]*) --hash=sha256:([a-f0-9]{64})", line
        )
        require(m and m[1] not in pins, "invalid or duplicate pin")
        pins[m[1]] = (m[2], m[3])
    require(pins, "empty lock")
    return pins


def check_files(folder, expected):
    require(
        folder.is_dir() and not folder.is_symlink() and not folder.is_junction(),
        "invalid wheel directory",
    )
    require(
        expected and {p.name for p in folder.iterdir()} == set(expected), "wheel inventory mismatch"
    )
    for name, want in expected.items():
        p = folder / name
        require(
            re.fullmatch(r"[a-zA-Z0-9_.+-]+[.]whl", name)
            and p.is_file()
            and not p.is_symlink()
            and sha(p) == want,
            "wheel digest: " + name,
        )


def deny_network(event, args):
    if event in {
        "socket.connect",
        "socket.getaddrinfo",
        "socket.sendto",
        "socket.gethostbyname",
        "socket.gethostbyaddr",
    }:
        raise PermissionError("Y12 network forbidden")


def kit(root):
    require(root.is_absolute() and not root.resolve().is_relative_to(ROOT), "external kit only")
    info = json.loads(MANIFEST.read_bytes())
    pins = parse_lock(LOCK.read_text("ascii"))
    require(
        info["revision"] == REV
        and info["lock"] == hashlib.sha256(LOCK.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "lock or revision mismatch",
    )
    spec = dict(
        line.split("==")
        for line in (HERE / "requirements.txt").read_text("ascii").splitlines()
        if line and not line.startswith("#")
    )
    spec.update(torch="2.14.0+cu126", transformers="5.28.0.dev0", pip="25.0.1")
    require(spec == {k: v[0] for k, v in pins.items()}, "requirements differ")
    for name in ("python-3.12.10-amd64.exe", "transformers.zip"):
        require(
            not (root / name).is_symlink() and sha(root / name) == info["sources"][name]["sha256"],
            "source digest: " + name,
        )
    with zipfile.ZipFile(root / "transformers.zip") as z:
        require(
            z.comment == REV.encode()
            and hashlib.sha256(z.read(f"transformers-{REV}/src/" + MODELING)).hexdigest() == MODEL_SHA,
            "archive source mismatch",
        )
    entries = info["runtime"]
    require(set(entries) == set(pins), "wrong package set")
    for name, item in entries.items():
        parts = item["file"].split("-")
        require(
            len(parts) == 5
            and parts[0].lower().replace("_", "-") == name
            and parts[1] == pins[name][0]
            and item["sha256"] == pins[name][1],
            "wheel identity: " + name,
        )
    check_files(root / "wheels", {item["file"]: item["sha256"] for item in entries.values()})
    check_files(root / "build-tools", {name: item["sha256"] for name, item in info["build"].items()})
    with zipfile.ZipFile(root / "wheels" / entries["transformers"]["file"]) as z:
        require(hashlib.sha256(z.read(MODELING)).hexdigest() == MODEL_SHA, "wheel modeling mismatch")
    return pins


def installed():
    require(sys.flags.isolated and sys.prefix != sys.base_prefix, "use isolated venv")
    expected = {n: v for n, (v, _) in parse_lock(LOCK.read_text("ascii")).items()}
    actual = {}
    for d in importlib.metadata.distributions():
        name = re.sub("[-_.]+", "-", d.name.lower())
        require(
            name not in actual
            and Path(d.locate_file("")).resolve().is_relative_to(Path(sys.prefix).resolve()),
            "untrusted or duplicate distribution",
        )
        actual[name] = d.version
    require(actual == expected, "installed distributions differ")
    site = Path(sys.prefix) / "Lib/site-packages"
    require(sha(site / MODELING) == MODEL_SHA, "installed source mismatch")
    print(json.dumps(actual, sort_keys=True))


def fresh_env(work):
    env = {
        k: os.environ[k]
        for k in ("SYSTEMROOT", "WINDIR", "COMSPEC", "PROCESSOR_ARCHITECTURE")
        if k in os.environ
    }
    env.update(
        PATH=str(Path(os.environ["SystemRoot"]) / "System32"),
        TEMP=str(work),
        TMP=str(work),
        HF_HOME=str(work / "empty-cache"),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        CUDA_VISIBLE_DEVICES="",
        PIP_CONFIG_FILE=os.devnull,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    return env


def install(root, dest):
    require(
        sys.version_info[:3] == (3, 12, 10)
        and sys.platform == "win32"
        and sys.maxsize > 2**32
        and sys.flags.isolated,
        "requires isolated Windows CPython 3.12.10 x64",
    )
    require(
        dest.is_absolute()
        and not dest.exists()
        and not dest.resolve().is_relative_to(ROOT)
        and not dest.resolve().is_relative_to(root.resolve()),
        "fresh external destination required",
    )
    pins = kit(root)
    dest.mkdir()
    env = fresh_env(dest)
    venv = dest / "venv"
    python = venv / "Scripts/python.exe"

    def call(label, cmd):
        with (dest / (label + ".log")).open("xb") as f:
            subprocess.run(
                cmd, cwd=dest, env=env, stdout=f, stderr=subprocess.STDOUT, check=True, timeout=1000
            )

    call("create", [sys.executable, "-I", "-m", "venv", str(venv)])
    launch = [str(python), "-I", str(Path(__file__).resolve())]
    call(
        "install",
        launch
        + [
            "pip",
            "install",
            "--no-index",
            "--no-cache-dir",
            "--only-binary=:all:",
            "--find-links",
            str(root / "wheels"),
            "--require-hashes",
            "-r",
            str(LOCK),
        ],
    )
    call("check", launch + ["pip", "check"])
    call("inventory", launch + ["inventory"])
    require(kit(root) == pins, "kit changed")
    print("PASS", len(pins), sha(dest / "inventory.log"))


if __name__ == "__main__":
    sys.addaudithook(deny_network)
    if sys.argv[1:] == ["inventory"]:
        installed()
    elif sys.argv[1:2] == ["pip"]:
        sys.argv = ["pip", "--isolated", "--disable-pip-version-check", *sys.argv[2:]]
        runpy.run_module("pip", run_name="__main__")
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--kit", type=Path, required=True)
        parser.add_argument("--dest", type=Path, required=True)
        args = parser.parse_args()
        install(args.kit, args.dest)
