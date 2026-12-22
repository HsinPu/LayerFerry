"""K06 short CPU integration test. Only trusted checkout programs, never suite commands."""

import argparse
import hashlib
import json
import os
import runpy
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REF = HERE / "reference"
MODEL = ROOT / "models/Tiny-Qwen4"
INV = ROOT / "docs/tiny-qwen4-tensors.csv"
BASE = Path(os.environ["LOCALAPPDATA"]) / "LayerFerry"
EXE = ROOT / "target/cpu/x86_64-pc-windows-msvc/release/layerferry.exe"
SHORT = "cf17f6dbac0256afc2882d88656c9699eb1b6f00714cd46aa25a14c5e77c37fe"
TEMPLATE = {
    "schema": 2,
    "scope": "cpu",
    "profile": "tiny-qwen4-v1",
    "reference": {
        "python": "cp312-y12-pair",
        "runner": "offline_replay.py",
        "lock": "requirements.lock",
        "lock_sha256": "d08a01abd68cb0261ae4e6efd133ceb2fe3e59419151bc990bb1471f6b699d3e",
        "runner_sha256": "8f48d004f6ec474b869aacdc4655507692bfba800fc1ca1363c15d6e7c8250cc",
        "source_sha256": "fcbdce6e9bb427c94c9d34b7c9155289fa9da22e35e3667916abe5db5e30acef",
    },
    "limits": {"timeout_ms": 900000, "evidence_bytes": 536870912},
    "work_dir": None,
    "cases": [
        {
            "id": "t00",
            "target": "verify",
            "depends": [],
            "input": "tiny",
            "repeat": 2,
            "variant": "directory",
            "expected": "PASS",
            "injection": None,
        },
        {
            "id": "p1",
            "target": "reference",
            "depends": ["t00"],
            "input": "lf-p1-v1",
            "repeat": 1,
            "variant": "synthetic",
            "expected": "PASS",
            "injection": None,
        },
        {
            "id": "y12",
            "target": "reference",
            "depends": ["t00"],
            "input": "short",
            "repeat": 2,
            "variant": "native",
            "expected": "PASS",
            "injection": None,
        },
        {
            "id": "fp32",
            "target": "cpu",
            "depends": ["p1", "y12"],
            "input": "short",
            "repeat": 1,
            "variant": "rust-cpu-fp32",
            "expected": "PASS",
            "injection": None,
        },
    ],
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def destination(path, protected):
    require(
        path.is_absolute() and not path.exists() and path.parent.is_dir(),
        "fresh absolute path required",
    )
    for root in [ROOT, *protected]:
        require(not path.resolve().is_relative_to(root.resolve()), "protected location")


def budget(size, elapsed):
    require(size <= 536870912 and elapsed < 900000, "K06 evidence or time limit")


def outcome(report, exe, code):
    require(
        report["exe"] == exe and report["reference"] == SHORT and report["selector"] == "native",
        "wrong candidate",
    )
    rows = report["rows"]
    failed = report["failed_cases"]
    errors = report["failures"]
    names = {x["file"] for x in rows}
    require(report["cases"] == len(rows) == len(names) == 31, "missing checkpoints")
    require(failed == sorted({e[0] for e in errors}) and set(failed) <= names, "invalid differences")
    require(
        report["passed"] == 31 - len(failed) and code == int(bool(errors)),
        "inconsistent comparison exit",
    )
    return ("FAIL", errors[0]) if errors else ("PASS", None)


def fixed():
    return dict(TEMPLATE, model_dir=MODEL.as_posix(), inventory=INV.as_posix())


def artifacts(out):
    files = {}
    for p in out.rglob("*"):
        require(not p.is_symlink() and not p.is_junction(), "links forbidden")
        if p.is_file() and p != out / "result.json":
            files[p.relative_to(out).as_posix()] = sha(p)
    return files


def verify_artifacts(out, pins):
    require(pins and artifacts(out) == pins, "missing, changed or extra evidence")


def recheck(out, pin):
    report = out / "result.json"
    require(not report.is_symlink() and sha(report) == pin, "wrong receipt digest")
    data = json.loads(report.read_bytes())
    verify_artifacts(out, data["artifacts"])
    require(data["scope"] == "k06-short-v1" and data["status"] in ("PASS", "FAIL"), "unknown receipt")
    verify = runpy.run_path(str(HERE / "audit_verify.py"))["audit"]
    pairs = list(out.glob("lf-*"))
    require(
        len(pairs) == 1 and verify(pairs[0], out / "verify.json", EXE) == data["verify"], "T00 invalid"
    )
    comparison = json.loads((out / "comparison.json").read_bytes())
    status, first = outcome(comparison, sha(EXE), data["events"][-1]["exit"])
    require(
        (status, first, comparison["passed"]) == (data["status"], data["first"], data["passed"])
        and sha(report) == pin,
        "changed result",
    )
    print("RECHECK", status, data["passed"])
    return int(status != "PASS")


def run(suite, out):
    started = time.monotonic()
    audit = runpy.run_path(str(HERE / "audit_verify.py"))["audit"]
    a, b = [BASE / f"y12-{s}-01" for s in "AB"]
    previous = BASE / "v0116-head-01/native"
    destination(out, [a, b, previous])
    require(
        suite.is_absolute()
        and not suite.resolve().is_relative_to(ROOT)
        and suite.stat().st_size <= 65536,
        "bad suite",
    )
    sources = [
        EXE,
        suite,
        INV,
        *[MODEL / n for n in ("config.json", "generation_config.json", "model.safetensors")],
        previous / "reference.json",
        Path(__file__),
        HERE / "audit_verify.py",
        *HERE.glob("verify*.ps1"),
        *[
            REF / n
            for n in (
                "requirements.lock",
                "offline_env.py",
                "offline_replay.py",
                "generate.py",
                "check_p1.py",
                "p1_ref.py",
                "compare.py",
            )
        ],
    ]

    def snapshot():
        return {str(p): sha(p) for p in sources}

    initial = snapshot()
    digest = initial[str(EXE)]
    receipt = subprocess.run(
        [EXE, "test", "tiny", "plan", "--suite", suite], capture_output=True, timeout=20, check=True
    )
    frozen = json.loads(receipt.stdout)
    plan = frozen["plan"]
    ref = plan["reference"]
    require(
        frozen["status"] == "PLAN_ONLY"
        and frozen["executed"] is False
        and frozen["suite_sha256"] == initial[str(suite)]
        and plan == fixed(),
        "unexpected plan",
    )
    require(
        sha(REF / "offline_replay.py") == ref["runner_sha256"]
        and sha(previous / "reference.json") == ref["source_sha256"]
        and hashlib.sha256((REF / "requirements.lock").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        == ref["lock_sha256"],
        "wrong reference source",
    )
    out.mkdir()
    save(out / "plan.json", frozen)
    events = []
    env = dict(os.environ, TEMP=str(out), TMP=str(out), HF_HUB_OFFLINE="1")

    def elapsed():
        return (time.monotonic() - started) * 1000

    def check():
        budget(sum(p.stat().st_size for p in out.rglob("*") if p.is_file()), elapsed())

    def call(label, cmd):
        check()
        require(snapshot() == initial, "changed input before " + label)
        with (out / (label + ".log")).open("xb") as log:
            proc = subprocess.run(
                cmd,
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=max(0.1, 900 - elapsed() / 1000),
            )
        events.append({"case": label, "exit": proc.returncode, "elapsed_ms": round(elapsed())})
        save(out / (label + ".exit.json"), events[-1])
        check()
        require(
            proc.returncode == 0 or (label == "fp32" and proc.returncode == 1),
            label + " failed; inspect log",
        )
        return proc.returncode

    def verify_payloads():
        for side in "ab":
            src = out / "replay" / side / "short"
            manifest = src / "reference.json"
            require(sha(manifest) == SHORT, "changed short manifest")
            for case in json.loads(manifest.read_bytes())["cases"]:
                require(sha(src / case["file"]) == case["sha256"], "changed NPZ")

    schema1 = out / "verify.json"
    save(
        schema1,
        {
            "schema": 1,
            "scope": "verify",
            "profile": plan["profile"],
            "model_dir": plan["model_dir"],
            "inventory": plan["inventory"],
        },
    )
    shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    call(
        "t00",
        [
            shell,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            HERE / "verify.ps1",
            "-Exe",
            EXE,
            "-Suite",
            schema1,
        ],
    )
    pairs = list(out.glob("lf-*"))
    require(len(pairs) == 1, "expected one T00 pair")
    verified = audit(pairs[0], schema1, EXE)
    require(verified["exe"] == digest, "wrong verifier")
    python = [sys.executable, "-I"]
    call("p1", [*python, REF / "check_p1.py", "--out", out / "synthetic"])
    p1 = json.loads((out / "synthetic/report.json").read_bytes())
    require(
        p1["status"] == "PASS" and p1["samples"]["rows"] == 52 and len(p1["controls"]) == 6, "bad P1"
    )
    call("y12", [*python, REF / "offline_replay.py", a, b, previous, out / "replay"])
    verify_payloads()
    report = out / "comparison.json"
    code = call(
        "fp32",
        [
            *python,
            REF / "compare.py",
            "--exe",
            EXE,
            "--model",
            MODEL,
            "--reference",
            out / "replay/a/short",
            "--report",
            report,
        ],
    )
    data = json.loads(report.read_bytes())
    status, first = outcome(data, digest, code)
    expected = json.loads((out / "replay/a/short/reference.json").read_bytes())["cases"]
    require([x["file"] for x in data["rows"]] == [x["file"] for x in expected], "wrong case order")
    verify_payloads()
    require(
        snapshot() == initial and audit(pairs[0], schema1, EXE) == verified,
        "changed input or revoked verification",
    )
    files = artifacts(out)
    result = {
        "status": status,
        "scope": "k06-short-v1",
        "events": events,
        "verify": verified,
        "inputs": initial,
        "artifacts": files,
        "passed": data["passed"],
        "first": first,
    }
    tmp = out / "result.tmp"
    save(tmp, result)
    check()
    require(
        snapshot() == initial and audit(pairs[0], schema1, EXE) == verified,
        "revoked during publication",
    )
    verify_artifacts(out, {**files, "result.tmp": sha(tmp)})
    check()
    tmp.rename(out / "result.json")
    print("receipt", sha(out / "result.json"))
    print(status, "k06-short-v1", data["passed"], first)
    return code


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", type=Path)
    parser.add_argument("--recheck")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--init", action="store_true")
    args = parser.parse_args()
    if args.recheck is not None:
        require(
            args.out is not None and args.suite is None and not args.init,
            "recheck requires only output and digest",
        )
        sys.exit(recheck(args.out, args.recheck))
    require(args.suite is not None, "missing suite")
    if args.init:
        require(args.out is None, "unexpected --out")
        destination(args.suite, [])
        save(args.suite, fixed())
    else:
        require(args.out is not None, "missing --out")
        sys.exit(run(args.suite, args.out))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        if isinstance(exc, subprocess.CalledProcessError) and exc.returncode == 2:
            code = 2
        elif isinstance(exc, subprocess.TimeoutExpired):
            code = 3
        elif isinstance(exc, ValueError) and str(exc) in {
            "unexpected plan",
            "bad suite",
            "fresh absolute path required",
            "protected location",
            "recheck requires only output and digest",
            "unexpected --out",
            "missing suite",
            "missing --out",
        }:
            code = 2
        else:
            code = 4
        print(
            json.dumps(
                {"status": "BLOCKED" if code == 3 else "ERROR", "reason": str(exc), "exit": code}
            ),
            file=sys.stderr,
        )
        sys.exit(code)
