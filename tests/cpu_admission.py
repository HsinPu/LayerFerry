"""CPU baseline for isolated device experiments, never a T03 or release certificate."""

import argparse
import hashlib
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = Path(os.environ["LOCALAPPDATA"]) / "LayerFerry"
PIN = "f12e9c8b50a63c80cd7e1fd1cd08f4455baa81c4ee42fb1e8495db410486a147"
D = runpy.run_path(str(HERE / "reference/cpu_close_report.py"))
tie = D["swap"]
require = D["require"]
sha = D["sha"]
read = D["read"]


def identical(old, new, exe):
    def encode(x):
        return json.dumps(x, sort_keys=True, allow_nan=False)

    return new.get("exe") == exe and encode({**old, "exe": exe}) == encode(new)


def decision(stable, controlled, safety):
    return {
        "experiment": all(x is True for x in (stable, controlled, safety)),
        "scope": "isolated-device-primitives-only",
        "primary": "stable-index-v1",
        "compatibility": "FAIL" if controlled is True else "UNCLASSIFIED",
        "t03": False,
        "release": False,
    }


def baseline():
    def pinned(path, h):
        raw = path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == h, "changed " + str(path))
        return json.loads(raw)

    old = pinned(BASE / "v0133-close-01/verified/summary.json", PIN)

    def get(name):
        return pinned(BASE / name, old["reports"][name]["sha256"])

    diag = get("v0133-diagnosis-02.json")
    control = get("v0133-close-01/control/control.json")
    require(
        diag["status"] == "FAIL" and control["status"] == "PASS" and not control["stable_failures"],
        "invalid prior diagnosis",
    )
    ops = {n: get("v0133-ops-01/verified/" + n + "/report.json") for n in D["STATIONS"]}
    q = get("v0133-ops-01/verified/y11/report.json")
    binary = get("v0133-close-01/y03-stable/report.json")["test_exe"]
    quant = D["operators"](ops, q, binary)
    require(
        quant == diag["y11"]
        and quant["stable-index-v1"]["passed"] == 261
        and quant["native"]["failed"]
        == ["prefix-2052", "prefix-2053", "force-4132", "force-4191", "force-4220"],
        "Y11 drift",
    )
    require(
        diag["y03_stable_events"] == 278
        and diag["y03_native"]["n"] == 2052
        and diag["y03_native"]["first"]["field"] == "7_selected_rows",
        "wrong Y03",
    )
    manifest = get("close-v0133-01/refs/native/a/native/reference.json")
    require(
        len(diag["native_first"]) == 4
        and {(r["position"], r["side"]) for r in diag["native_first"]}
        == {(n, s) for n in (2052, 2053) for s in "ab"},
        "missing controls",
    )
    for r in diag["native_first"]:
        n, side = r["position"], r["side"]
        sample = next(x for x in manifest["cases"] if x["name"] == f"length-{n}")
        event = next(
            x for x in control["events"][f"fp32-{n}-{side}"] if x["n"] == n and x["layer"] == 3
        )
        require(r["first_field"] == "3_selected_rows", "different first divergence")
        tie(event, sample["boundary_" + side][0], r["removed"], r["added"])
    for file, h in old["sources"].items():
        if file.startswith(
            ("src/cpu/", "src/qwen4/", "src/runtime/", "src/context/", "src/model/")
        ) or file in ("tests/reference/generate.py", "tests/reference/compare.py"):
            require(sha(ROOT / file) == h, "requalify changed source: " + file)
    for name, h in old["model_files"].items():
        require(sha(ROOT / "models/Tiny-Qwen4" / name) == h, "model mismatch")
    return {m: get(f"close-v0133-02/candidate/{m}-comparison.json") for m in ("native", "stable")}


def evaluate(out):
    reference = BASE / "close-v0133-01/refs"
    D["PHASE"]["K"]["destination"](
        out, [reference, BASE / "close-v0133-02", BASE / "v0133-close-01", BASE / "v0133-ops-01"]
    )
    old = baseline()
    job = out
    out.mkdir()
    exe = ROOT / "target/cpu/x86_64-pc-windows-msvc/release/layerferry.exe"
    binary = sha(exe)
    require(
        subprocess.check_output([exe, "--version"], timeout=10).strip() == b"layerferry 0.1.34",
        "wrong candidate",
    )
    model = ROOT / "models/Tiny-Qwen4"
    save = D["PHASE"]["save"]
    save(
        job / "directory.json",
        {
            "schema": 1,
            "scope": "verify",
            "profile": "tiny-qwen4-v1",
            "model_dir": str(model),
            "inventory": str(ROOT / "docs/tiny-qwen4-tensors.csv"),
        },
    )
    shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    with (out / "watch.log").open("xb") as log:
        subprocess.run(
            [
                shell,
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                HERE / "verify.ps1",
                "-Suite",
                job / "directory.json",
                "-Exe",
                exe,
            ],
            env=dict(os.environ, TEMP=str(out), TMP=str(out)),
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=300,
        )
    pair = runpy.run_path(str(HERE / "audit_verify.py"))["audit"]
    roots = list(job.glob("lf-*"))
    require(len(roots) == 1, "expected a pair")
    proof = pair(roots[0], job / "directory.json", exe)
    require(proof["exe"] == binary and all(r["version"] == "0.1.34" for r in proof["runs"]), "bad pair")
    matches = {}
    frozen = {}
    codes = {}
    for m in ("stable", "native"):
        src = reference / m / "a" / m
        path = out / (m + ".json")
        require(sha(src / "reference.json") == old[m]["reference"], "changed reference")
        with (out / (m + ".log")).open("xb") as log:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    HERE / "reference/compare.py",
                    "--model",
                    model,
                    "--reference",
                    src,
                    "--exe",
                    exe,
                    "--report",
                    path,
                ],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=800,
            )
        codes[m] = proc.returncode
        require(proc.returncode in (0, 1) and path.is_file(), "comparison incomplete")
        raw = path.read_bytes()
        frozen[m] = hashlib.sha256(raw).hexdigest()
        new = json.loads(raw)
        matches[m] = identical(old[m], new, binary) and proc.returncode == int(bool(new["failures"]))
    safety = True
    tests = {}
    build = subprocess.check_output(
        [
            "cargo",
            "test",
            "--release",
            "--frozen",
            "--no-default-features",
            "--lib",
            "--no-run",
            "--message-format=json",
        ],
        cwd=ROOT,
        timeout=300,
    )
    binaries = [
        row["executable"] for line in build.splitlines() if (row := json.loads(line)).get("executable")
    ]
    require(len(binaries) == 1, "expected one library test binary")
    engine = Path(binaries[0])
    test_hash = sha(engine)
    for key, flags, count in [
        ("k04_timeout_releases", ["--ignored"], 1),
        ("k04_cancel_during", ["--ignored"], 1),
        ("k02_partial_publication", [], 1),
        ("contract::event::tests", [], 2),
    ]:
        p = subprocess.run([engine, *flags, key], capture_output=True, timeout=120, cwd=ROOT)
        with (out / (key.replace(":", "_") + ".log")).open("xb") as f:
            f.write(p.stdout + p.stderr)
        tests[key] = (
            p.returncode == 0 and f"test result: ok. {count} passed; 0 failed".encode() in p.stdout
        )
        safety &= tests[key]
    require(
        sha(engine) == test_hash
        and sha(exe) == binary
        and pair(roots[0], job / "directory.json", exe) == proof,
        "changed build or revoked pair",
    )
    require(all(sha(job / f"{m}.json") == h for m, h in frozen.items()), "changed comparison")
    require(baseline() == old, "changed baseline")
    gate = decision(matches["stable"], matches["native"], safety)
    report = {
        "schema": "cpu-experiment-v1",
        "prior": PIN,
        "exe": binary,
        "test_exe": test_hash,
        "pair": proof,
        "comparisons": frozen,
        "exact_match": matches,
        "exit_codes": codes,
        "faults": tests,
        "gate": gate,
    }
    D["PHASE"]["save"](out / "admission.json", report)
    print(gate, sha(out / "admission.json"))
    return int(not gate["experiment"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    raise SystemExit(evaluate(args.out))
