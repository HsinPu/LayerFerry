"""Y12 short and long offline replay on two separately installed local environments."""

import argparse
import json
import math
import runpy
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = runpy.run_path(str(HERE / "offline_env.py"))
require, sha, ROOT = E["require"], E["sha"], E["ROOT"]
MODEL = ROOT / "models/Tiny-Qwen4"
BASE = "fcbdce6e9bb427c94c9d34b7c9155289fa9da22e35e3667916abe5db5e30acef"


def locations(a, b, out):
    for path in (a, b, out):
        require(
            path.is_absolute() and not path.resolve().is_relative_to(ROOT),
            "external absolute paths only",
        )
    for x, y in [(a, b), (a, out), (b, out)]:
        require(
            not x.resolve().is_relative_to(y.resolve()) and not y.resolve().is_relative_to(x.resolve()),
            "overlapping locations",
        )
    require(not out.exists(), "output already exists")
    interpreters = [p / "venv/Scripts/python.exe" for p in (a, b)]
    require(
        all(p.is_file() and not p.is_symlink() for p in interpreters)
        and not interpreters[0].samefile(interpreters[1]),
        "not two separate interpreters",
    )
    return interpreters


STABLE = "6e536ccc53afdf686653bf0b39f11b388c0518d20a5c1b9aab47a21082d3e7cd"
MODES = {"short": BASE, "native": BASE, "stable": STABLE}


class NetworkGuard:
    def __init__(self):
        self.attempts = 0

    def __call__(self, event, args):
        try:
            E["deny_network"](event, args)
        except PermissionError:
            self.attempts += 1
            raise

    def finish(self):
        require(self.attempts == 0, "network attempted during replay")


def long_case(row):
    tokens = row["generated"]
    scores = row["scores"]
    require(
        row["name"] == "long-decode" and row["file"] == "long-decode-127.npz" and row["chunk"] == 512,
        "wrong long case",
    )
    require(row["prompt"] == [(17 * i + 42) % 8192 for i in range(4096)], "wrong 4096 prefix")
    require(len(tokens) == len(scores) == 128 and tokens[-1] == row["next_id"], "incomplete 128 decode")
    require(
        all(type(x) is int and 0 <= x < 248320 for x in tokens)
        and not set(tokens[:-1]) & {248044, 248046},
        "bad token sequence",
    )
    require(all(type(x) is float and math.isfinite(x) for x in scores), "bad selected score")


def match(actual, expected, mode="short"):
    require(mode in MODES, "unknown selector")
    n = 31 if mode == "short" else 50
    require(
        len(actual) == len(expected) == n and len({r["file"] for r in actual}) == n,
        "incomplete or duplicate cases",
    )
    require(actual == expected, "case or digest mismatch")
    if mode != "short":
        long_case(actual[-1])


def guarded(mode):
    guard = NetworkGuard()
    sys.addaudithook(guard)
    E["installed"]()
    import transformers.models.qwen4_moe.modeling_qwen4_moe as hf

    path = Path(hf.__file__).resolve()
    require(
        path.is_relative_to(Path(sys.prefix).resolve()) and sha(path) == E["MODEL_SHA"],
        "wrong imported class",
    )
    require(not any(Path(p).resolve().is_relative_to(MODEL) for p in sys.path), "model on import path")
    sys.argv = [str(HERE / "generate.py"), "--model", str(MODEL), "--out", str(Path.cwd() / mode)]
    if mode != "short":
        sys.argv += ["--extended", "--long-decode"]
    if mode == "stable":
        sys.argv += ["--stable-index"]
    runpy.run_path(sys.argv[0], run_name="__main__")
    guard.finish()


def replay(a, b, previous, out, mode="short"):
    paths = locations(a, b, out)
    require(mode in MODES, "unknown mode")
    require(
        previous.is_absolute() and not out.resolve().is_relative_to(previous.resolve()),
        "separate baseline required",
    )
    manifest = previous / "reference.json"
    pin = MODES[mode]
    require(sha(manifest) == pin, "wrong pinned reference")
    original = json.loads(manifest.read_bytes())
    expected = original["cases"]
    if mode == "short":
        expected = [r for r in expected if not r["name"].startswith(("length-", "long-"))]
    match(expected, expected, mode)

    def inputs():
        return {
            p.name: sha(p)
            for p in [
                E["LOCK"],
                E["MANIFEST"],
                HERE / "generate.py",
                HERE / "offline_env.py",
                Path(__file__),
                *(MODEL / name for name in original["files"]),
            ]
        }

    initial = inputs()
    require(
        initial["generate.py"] == original["generator"]
        and all(initial[n] == v for n, v in original["files"].items()),
        "changed generator or model",
    )
    for case in expected:
        require(sha(previous / case["file"]) == case["sha256"], "invalid baseline payload")
    out.mkdir()
    runs = []
    for label, python in zip(["a", "b"], paths, strict=True):
        work = out / label
        work.mkdir()
        env = E["fresh_env"](work)
        for name, cmd in [
            ("pip", [str(HERE / "offline_env.py"), "pip", "check"]),
            ("generate", [str(Path(__file__).resolve()), "--child", mode]),
        ]:
            with (work / (name + ".log")).open("xb") as f:
                subprocess.run(
                    [str(python), "-I", *cmd],
                    cwd=work,
                    env=env,
                    timeout=1200,
                    check=True,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                )
        src = work / mode
        record = json.loads((src / "reference.json").read_bytes())
        match(record["cases"], expected, mode)
        for field in (
            "files",
            "versions",
            "model_source",
            "generator",
            "device",
            "dtype",
            "threads",
            "selector",
        ):
            require(original[field] == record[field], "different source or execution contract")
        require(
            record["extended"] is (mode != "short") and record["long_decode"] is (mode != "short"),
            "wrong scope",
        )
        runs.append(sha(src / "reference.json"))
        if mode != "short":
            require(runs[-1] == pin, "different full manifest")
    require(
        runs[0] == runs[1] and sha(manifest) == pin and inputs() == initial,
        "changed inputs or inconsistent rerun",
    )
    for folder in [previous, out / "a" / mode, out / "b" / mode]:
        if folder != previous:
            require(
                sha(folder / "reference.json") == runs[0]
                and {p.name for p in folder.iterdir()}
                == {"reference.json", *(x["file"] for x in expected)},
                "unexpected artifacts",
            )
        for row in expected:
            file = folder / row["file"]
            require(not file.is_symlink() and sha(file) == row["sha256"], "different array payload")
    report = {
        "status": "PASS",
        "scope": mode + " CPU, two isolated installs",
        "cases_per_environment": len(expected),
        "manifest": runs[0],
        "baseline": pin,
        "inputs": initial,
        "python_network_attempts": 0,
    }
    if mode != "short":
        last = expected[-1]
        report["decode"] = {
            "prompt": len(last["prompt"]),
            "generated": len(last["generated"]),
            "last_processed": len(last["prompt"]) + len(last["generated"]) - 1,
            "next_id": last["next_id"],
        }
    with (out / "report.json").open("x") as f:
        json.dump(report, f, indent=2)
    print("PASS", mode, len(runs), len(expected), sha(out / "report.json"))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--child" and sys.argv[2] in MODES:
        guarded(sys.argv[2])
    else:
        p = argparse.ArgumentParser()
        for name in ("a", "b", "previous", "out"):
            p.add_argument(name, type=Path)
        p.add_argument("--mode", choices=MODES, default="short")
        args = p.parse_args()
        replay(args.a, args.b, args.previous, args.out, args.mode)
