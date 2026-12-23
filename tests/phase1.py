"""Phase-one CPU audit. Checkpoints are development evidence, never CUDA approval."""

import argparse
import copy
import hashlib
import json
import os
import platform
import runpy
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
K = runpy.run_path(str(HERE / "k06_cpu.py"))
ROOT, REF, MODEL, BASE, EXE = [K[n] for n in ("ROOT", "REF", "MODEL", "BASE", "EXE")]
sha, require, save = K["sha"], K["require"], K["save"]
BENCH = EXE.parent / "examples/cpu_baseline.exe"
MODES = ("native", "stable")
OLD = BASE / "v0126-k06-01/verified"
PINS = {
    "native": "16459ae17b5b717382c4a5cd79e3272a7b6605a03ac89df56a25d648496903bb",
    "stable": "0e51ac56311e696581ff3251abfd353fb090bcceb7acaf4707e7355cfbadcd43",
}
PREV = BASE / "v0116-head-01"
PAIR = [BASE / f"y12-{v}-01" for v in "AB"]
PY = [sys.executable, "-I"]


def plan():
    p = copy.deepcopy(K["fixed"]())
    p["limits"] = {"timeout_ms": 3600000, "evidence_bytes": 2147483648}
    p["reference"]["stable_sha256"] = "6e536ccc53afdf686653bf0b39f11b388c0518d20a5c1b9aab47a21082d3e7cd"
    p["cases"].extend(
        [
            {
                "id": "native-replay",
                "target": "reference",
                "depends": ["fp32"],
                "input": "extended-4096-128",
                "repeat": 2,
                "variant": "native",
                "expected": "PASS",
                "injection": None,
            },
            {
                "id": "native-compare",
                "target": "cpu",
                "depends": ["native-replay"],
                "input": "extended-4096-128",
                "repeat": 1,
                "variant": "native",
                "expected": "PASS",
                "injection": None,
            },
            {
                "id": "stable-replay",
                "target": "reference",
                "depends": ["fp32"],
                "input": "extended-4096-128",
                "repeat": 2,
                "variant": "stable",
                "expected": "PASS",
                "injection": None,
            },
            {
                "id": "stable-compare",
                "target": "cpu",
                "depends": ["stable-replay"],
                "input": "extended-4096-128",
                "repeat": 1,
                "variant": "stable",
                "expected": "PASS",
                "injection": None,
            },
            {
                "id": "timing",
                "target": "cpu",
                "depends": ["fp32"],
                "input": "42+32",
                "repeat": 3,
                "variant": "cold-warm-restart",
                "expected": "PASS",
                "injection": None,
            },
        ]
    )
    return p


def read(p):
    return json.loads(p.read_bytes())


def canonical(x):
    return json.dumps(x, allow_nan=False, sort_keys=True, separators=(",", ":"))


def difference(before, now):
    a, b = (Counter(map(canonical, x)) for x in (before, now))
    new = b - a
    removed = a - b
    kind = "REGRESSION" if new else "KNOWN_FAILURE" if now else "CLEARED" if before else "PASS"
    return {
        "kind": kind,
        "new": new.total(),
        "removed": removed.total(),
        "known": (a & b).total(),
        "first": next(iter(now), None),
        "first_new": next((r for r in now if canonical(r) in new), None),
    }


def gate(results):
    blockers = [mode + " numeric mismatch" for mode in MODES if results[mode]["passed"] != 50]
    blockers.extend(
        [
            "T00 remaining fault timing",
            "T01 native Y03 state qualification and OS isolation",
            "T02 Y07 and sequence coverage review",
            "Rust full schema 2 and T09 release audit",
        ]
    )
    return {"cuda_ready": not blockers, "blockers": blockers}


def inventory(root):
    require(root.is_dir() and not root.is_symlink() and not root.is_junction(), "invalid batch")
    result = {}
    size = 0
    for path in root.rglob("*"):
        require(not path.is_symlink() and not path.is_junction(), "linked artifact")
        if path.is_file() and path != root / "batch.json":
            size += path.stat().st_size
            require(size <= 2**31, "evidence limit")
            result[path.relative_to(root).as_posix()] = sha(path)
    return result


def location(root):
    # Paths reject relocation; directory identity also rejects a copy put back at the old path.
    require(
        root.is_dir() and not root.is_symlink() and not root.is_junction(), "invalid batch location"
    )
    resolved = root.resolve(strict=True)
    info = resolved.stat()
    require(info.st_ino != 0, "unavailable batch location identity")
    return {"path": str(resolved), "device": str(info.st_dev), "directory": str(info.st_ino)}


def seal(root, status, details):
    path = root / "batch.json"
    if path.exists():
        raise FileExistsError(path)
    origin = location(root)
    payload = {
        "seal_version": 2,
        "origin": origin,
        "status": status,
        "details": details,
        "files": inventory(root),
    }
    tmp = root / "batch.tmp"
    with tmp.open("x", encoding="utf8") as f:
        f.write(canonical(payload))
        f.flush()
        os.fsync(f.fileno())
    require(read(tmp) == payload, "incomplete seal")
    require(location(root) == origin, "changed batch location")
    tmp.rename(path)
    require(location(root) == origin and read(path) == payload, "changed batch location or seal")
    return sha(path)


def check(root, pin, key, *, allow_failed=False):
    path = root / "batch.json"
    require(path.is_file() and not path.is_symlink() and sha(path) == pin, "wrong seal")
    origin = location(root)
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "changed seal")
    record = json.loads(raw)
    require(
        record.get("seal_version") == 2 and record.get("origin") == origin,
        "unbound or changed batch location",
    )
    require(
        record["details"]["key"] == key
        and record["status"] in (("PASS", "FAIL") if allow_failed else ("PASS",)),
        "not reusable",
    )
    require(inventory(root) == record["files"] and sha(path) == pin, "damaged or revoked artifacts")
    require(location(root) == origin, "changed batch location")
    return record


def identity():
    files = [
        EXE,
        BENCH,
        Path(__file__),
        HERE / "k06_cpu.py",
        HERE / "audit_verify.py",
        *HERE.glob("verify*.ps1"),
        K["INV"],
        *[MODEL / n for n in ("config.json", "generation_config.json", "model.safetensors")],
        *[
            REF / n
            for n in (
                "requirements.lock",
                "offline_sources.json",
                "offline_env.py",
                "offline_replay.py",
                "generate.py",
                "check_offline_long.py",
                "compare.py",
                "p1_ref.py",
                "check_p1.py",
            )
        ],
        ROOT / "docs/p1-reference.csv",
        Path(sys.executable),
    ]
    for p in PAIR:
        files.extend(
            [
                p / "venv/Scripts/python.exe",
                p / "inventory.log",
                p / "venv/Lib/site-packages/transformers/models/qwen4_moe/modeling_qwen4_moe.py",
            ]
        )
    for mode in MODES:
        file = OLD / (mode + ".json")
        require(sha(file) == PINS[mode], "changed v0.1.26 report")
        files.extend([file, PREV / mode / "reference.json"])
    data = {
        "inputs": {str(p): sha(p) for p in files},
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "host": platform.node(),
        "python": sys.version,
        "plan": plan(),
    }
    return hashlib.sha256(canonical(data).encode()).hexdigest(), data


def timing(runs, ids):
    require(
        len(runs) == 3 and len(ids) == 32 and len({x["pid"] for x in runs}) == 3,
        "missing process restart",
    )
    for x in runs:
        require(
            x["version"] == "0.1.34"
            and x["model"] == "74bfd7f35cdb65070ed6c61a334c56d3e4fc4e198c0ef1f3f853234771e39805"
            and x["load_ns"] > 0,
            "wrong benchmark",
        )
        require(
            [s["label"] for s in x["samples"]] == ["cold", "warm"]
            and all(
                s["ids"] == ids and s["processed"] == 32 and s["elapsed_ns"] > 0 for s in x["samples"]
            ),
            "timing output mismatch",
        )
    return {
        "load_ms": statistics.median(x["load_ns"] for x in runs) / 1e6,
        **{
            label + "_tokens_per_s": statistics.median(
                32e9 / x["samples"][i]["elapsed_ns"] for x in runs
            )
            for i, label in enumerate(("cold", "warm"))
        },
    }


def audit(out, pin, key):
    record = check(out, pin, key, allow_failed=True)
    details = record["details"]
    root = out
    if "parent" in details:
        link = details["parent"]
        root = Path(link["path"])
        parent = check(root, link["pin"], key)
        require(parent["details"]["scope"] == "references", "wrong parent")
    short = root / "short"
    require(K["recheck"](short, sha(short / "result.json")) == 0, "bad pair")
    if details["scope"] == "cpu":
        for mode in MODES:
            old = read(OLD / (mode + ".json"))
            new = read(out / (mode + "-comparison.json"))
            diff = difference(old["failures"], new["failures"])
            require(
                details["comparisons"][mode]
                == {**diff, "passed": new["passed"], "failed": new["failed_cases"]},
                "changed comparison",
            )
        require(details["gate"] == gate(details["comparisons"]), "changed admission")
    if "parent" in details:
        check(root, details["parent"]["pin"], key)
    check(out, pin, key, allow_failed=True)
    print("AUDIT", record["status"], details["scope"])
    return int(record["status"] == "FAIL")


def execute(args):
    if args.audit:
        require(args.pin and not args.prepare and not args.resume, "audit requires digest only")
        return audit(args.out, args.pin, identity()[0])
    end = time.monotonic() + 3600
    out = args.out
    old = args.resume
    require(
        old is None or (old.is_absolute() and not old.resolve().is_relative_to(ROOT)),
        "external checkpoint only",
    )
    require((old is None) == (args.pin is None) and not (old and args.prepare), "invalid continuation")
    K["destination"](out, [*PAIR, PREV, OLD, *([old] if old else [])])
    key, env = identity()
    out.mkdir()
    stage = "plan"
    details = {"key": key, "events": []}
    save(out / "identity.json", env)

    def run(label, command, allowed=(0,)):
        nonlocal stage
        stage = label
        left = end - time.monotonic()
        require(left > 0, "deadline")
        with (out / (label + ".log")).open("xb") as log:
            proc = subprocess.run(
                command,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=left,
                env=dict(os.environ, HF_HUB_OFFLINE="1"),
            )
        details["events"].append([label, proc.returncode])
        require(proc.returncode in allowed, label + " failed")
        return proc.returncode

    def validate(root):
        short = root / "short"
        require(K["recheck"](short, sha(short / "result.json")) == 0, "short audit")
        for mode in MODES:
            item = read(root / mode / "report.json")
            require(
                item["status"] == "PASS"
                and item["manifest"] == read(OLD / (mode + ".json"))["reference"]
                and item["cases_per_environment"] == 50,
                "invalid reference",
            )
            for side in "ab":
                report = read(root / (mode + side + ".json"))
                require(
                    report["passed"] == 50
                    and not report["failed"]
                    and report["manifest"] == item["manifest"],
                    "invalid cross-check",
                )

    try:
        suite = out / "plan.json"
        save(suite, plan())
        run("plan", [EXE, "test", "tiny", "plan", "--suite", suite])
        frozen = read(out / "plan.log")
        require(
            frozen["plan"] == plan()
            and frozen["suite_sha256"] == sha(suite)
            and frozen["executed"] is False,
            "plan mismatch",
        )
        if old:
            stage = "resume"
            parent = check(old, args.pin, key)
            require(parent["details"]["scope"] == "references", "not a reference checkpoint")
            validate(old)
            root = old
            details["parent"] = {"path": str(old), "pin": args.pin}
        else:
            root = out
            short = out / "short.json"
            save(short, K["fixed"]())
            run("short", PY + [HERE / "k06_cpu.py", "--suite", short, "--out", out / "short"])
            for mode in MODES:
                run(
                    mode,
                    PY + [REF / "offline_replay.py", *PAIR, PREV / mode, out / mode, "--mode", mode],
                )
                for side in "ab":
                    run(
                        mode + side,
                        PY
                        + [
                            REF / "check_offline_long.py",
                            out / mode / side / mode,
                            mode,
                            out / (mode + side + ".json"),
                        ],
                    )
            validate(root)
            require(identity()[0] == key, "changed inputs")
            if args.prepare:
                details["scope"] = "references"
                print("CHECKPOINT", seal(out, "PASS", details))
                return 0
        details["scope"] = "cpu"
        results = {}
        details["comparisons"] = results
        for mode in MODES:
            file = out / (mode + "-comparison.json")
            src = root / mode / "a" / mode
            code = run(
                mode + "-compare",
                PY
                + [
                    REF / "compare.py",
                    "--model",
                    MODEL,
                    "--exe",
                    EXE,
                    "--reference",
                    src,
                    "--report",
                    file,
                ],
                (0, 1),
            )
            x = read(file)
            before = read(OLD / (mode + ".json"))
            errors = x["failures"]
            failed = sorted({r[0] for r in errors})
            require(
                x["exe"] == sha(EXE)
                and x["reference"] == before["reference"] == sha(src / "reference.json")
                and x["selector"] == before["selector"],
                "wrong comparison",
            )
            names = [r["file"] for r in x["rows"]]
            require(
                names == [r["file"] for r in before["rows"]]
                and set(failed) <= set(names)
                and x["cases"] == 50
                and x["failed_cases"] == failed
                and x["passed"] == 50 - len(failed)
                and code == int(bool(errors)),
                "incomplete comparison",
            )
            results[mode] = {
                **difference(before["failures"], errors),
                "passed": x["passed"],
                "failed": failed,
            }
        run(
            "control",
            [EXE, "tiny", "infer", "--model-dir", MODEL, "--ids", "42", "--max-new-tokens", "32"],
        )
        for i in range(3):
            run(f"timing-{i}", [BENCH])
        details["timing"] = timing(
            [read(out / f"timing-{i}.log") for i in range(3)],
            read(out / "control.log")["generated_ids"],
        )
        stage = "publish"
        validate(root)
        require(identity()[0] == key and time.monotonic() < end, "inputs changed or timed out")
        if old:
            check(old, args.pin, key)
        details["gate"] = gate(results)
        details["first_failure"] = next(
            (results[k]["first"] for k in MODES if results[k]["first"]), None
        )
        status = "PASS" if all(x["passed"] == 50 for x in results.values()) else "FAIL"
        print(status, seal(out, status, details), results, details["timing"])
        return int(status == "FAIL")
    except (Exception, KeyboardInterrupt) as exc:
        details.update(stage=stage, reason=repr(exc))
        status = "BLOCKED" if isinstance(exc, KeyboardInterrupt) else "ERROR"
        print(status, stage, repr(exc), seal(out, status, details))
        return 3 if status == "BLOCKED" else 4


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--pin")
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    try:
        sys.exit(execute(args))
    except Exception as exc:
        print("ERROR", repr(exc))
        sys.exit(4)
