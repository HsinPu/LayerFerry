"""Bounded, fresh-only workstation subset. Never publishes a formal T03 pass."""

import argparse
import hashlib
import json
import os
import platform
import runpy
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
A = runpy.run_path(str(HERE / "audit_verify.py"))
require, encode, read, parse = A["require"], A["encode"], A["read"], A["parse"]
SPEC = "a93ef2913987046ba5e16d84cda8df5b2150aededc26703e542856282b0d6d45"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def pin(path):
    return sha(read(path))


def validate(p, exe):
    require(
        p["schema"] == 3
        and p["scope"] == "workstation"
        and p["profile"] == "tiny-qwen4-v1"
        and p["expected_model_id"] == A["MODEL"],
        "profile",
    )
    require(
        p["status"] == "PLAN_ONLY" and all(p[k] is False for k in ("executed", "t03", "release")),
        "not a preview",
    )
    spec = p["spec"]
    env = p["environment"]
    binary = pin(exe)
    require(
        sha(encode(spec)) == p["spec_sha256"] == SPEC and binary == p["exe_sha256"], "build or spec"
    )
    require(
        env["version"] == "0.2.8-dev.24"
        and env["target"] == "x86_64-pc-windows-msvc"
        and env["features"] == ["cuda"],
        "target",
    )
    require(
        env["python"] == platform.python_version()
        and env["numpy"] == np.__version__
        and env["lock"] == pin(HERE / "reference/requirements.lock"),
        "runtime",
    )
    require(env["host_sha256"] == sha(socket.gethostname().split(".")[0].lower().encode()), "host")
    devices = env["devices"]
    require(
        len(devices) == 2
        and devices[0]["id"] < devices[1]["id"]
        and all(d["cc"] == [7, 5] for d in devices),
        "devices",
    )
    for file, h in spec["tools"].items():
        require(pin(HERE / file) == h, "tool changed: " + file)
    require(
        pin(ROOT / "docs/tiny-qwen4-tensors.csv") == spec["inventory"]
        and sha(read(ROOT / "docs/p1-reference.csv").replace(b"\r\n", b"\n")) == spec["p1"],
        "inputs",
    )
    contract = sha(encode(env))
    require(contract == p["environment_sha256"], "environment")
    parts = [bytes.fromhex(x) for x in (A["MODEL"], SPEC, binary, contract)]
    require(sha(encode([3, "workstation", "tiny-qwen4-v1", *parts])) == p["suite_id"], "N09 identity")


def discover(exe):
    p = parse(subprocess.check_output([exe, "lab", "cuda", "plan"], cwd=ROOT, timeout=60))
    validate(p, exe)
    return p


def save(path, value):
    with path.open("xb") as f:
        f.write(json.dumps(value, indent=2, allow_nan=False).encode())


BRANCHES = {
    "short-native": "short-native",
    "short-stable": "short",
    "native": "native",
    "stable": "stable",
}


def branch(mode):
    require(mode in BRANCHES, "unknown Y03 branch")
    return ("short" if mode.startswith("short-") else "long", mode.removeprefix("short-"))


def eligibility(q):
    case = q.get("case", "long")
    require(case in ("short", "long"), "unknown case")
    limit = 156 if case == "short" else 284
    count = q["events"]
    first = q["first"]
    require(type(count) is int and 0 < count <= limit, "invalid event count")
    if q["status"] == "PASS":
        require(count == limit and first is None, "incomplete PASS")
        return True
    require(
        q["status"] == "FAIL" and isinstance(first, dict) and first.get("errors", 0) > 0,
        "unconfirmed failure",
    )
    return False


def installs(out):
    # The wheel installations are inputs, not part of the evidence byte budget.
    roots = [out.parent / name for name in ("a", "b")]
    paths = [root / "venv/Scripts/python.exe" for root in roots]
    require(not paths[0].samefile(paths[1]), "identical Python installation")
    E = runpy.run_path(str(HERE / "reference/offline_env.py"))
    expected = {k: v for k, (v, _) in E["parse_lock"](E["LOCK"].read_text("ascii")).items()}
    for root in roots:
        require(
            parse(read(root / "inventory.log")) == expected and len(expected) == 43,
            "wrong install inventory",
        )
        require(
            read(root / "check.log").strip() == b"No broken requirements found.", "pip check failed"
        )
    return {
        root.name: {
            f: pin(root / f)
            for f in ("inventory.log", "check.log", "install.log", "venv/Scripts/python.exe")
        }
        for root in roots
    }


def verify_refs(base, out, spec, mode):
    case, selector = branch(mode)
    root = out / ("y12-" + selector)
    r = parse(read(root / "report.json"))
    expected = spec[selector]
    require(
        r["status"] == "PASS"
        and r["baseline"] == r["manifest"] == expected
        and r["cases_per_environment"] == 50
        and r["python_network_attempts"] == 0
        and r["decode"] == {"prompt": 4096, "generated": 128, "last_processed": 4223, "next_id": 77697},
        "Y12 replay",
    )
    for side in "ab":
        folder = root / side / selector
        manifest = folder / "reference.json"
        require(pin(manifest) == expected, "wrong rebuilt reference")
        cases = parse(read(manifest))["cases"]
        check = parse(read(out / f"cold-{selector}-{side}.json"))
        require(
            check["manifest"] == expected
            and check["passed"] == 50
            and not check["failed"]
            and [x["file"] for x in check["rows"]] == [x["file"] for x in cases]
            and all(not x["errors"] for x in check["rows"]),
            "cold vs cache",
        )
        for item in cases:
            require(pin(folder / item["file"]) == item["sha256"], "changed Y12 data")
    Y = runpy.run_path(str(HERE / "reference/check_y03.py"))
    folder = base / "v017-z06-01" / ("b2-" + BRANCHES[mode])
    source = spec["y03"][mode]
    meta = Y["Z"]["reference"](folder, source)
    for row in meta["rows"]:
        require(pin(folder / f"{row['kind']}-{row['n']}.npz") == row["sha256"], "changed B segment")
    proof_dir = out / ("y03-" + mode)
    path = proof_dir / "qualification.json"
    q = parse(read(path))
    events = parse(read(proof_dir / "events.json"))
    require(
        q["reference"] == source
        and q["schema"] == "y03-v1"
        and q["case"] == meta["case"] == case
        and q["selector"]
        == meta["selector"]
        == ("native" if selector == "native" else "stable-index-v1")
        and q["samples"] == list(Y["Q"]["prefixes"](case))
        and q["scripts"] == Y["Q"]["scripts"](),
        "Y03 identity",
    )
    require(
        q["events"] == len(events)
        and [(e["kind"], e["n"], e["start"], e["end"]) for e in events]
        == Y["Q"]["coverage"](case)[: len(events)],
        "Y03 sequence",
    )
    require(
        set(q["faults"]) == set(Y["Y"]["FAULTS"])
        and all(f["errors"] > 0 and f["last_good"] == 3 and f["n"] == 4 for f in q["faults"].values()),
        "fault controls",
    )
    require(
        set(q["artifacts"]) == {x.name for x in proof_dir.iterdir()} - {"qualification.json"},
        "missing Y03 data",
    )
    for name, entry in q["artifacts"].items():
        item = proof_dir / name
        require(
            item.stat().st_size == entry["bytes"] and pin(item) == entry["sha256"], "changed Y03 data"
        )
    ok = eligibility(q)
    if ok:
        Y["qualified"](folder, proof_dir, pin(path))
    else:
        require(
            events[-1] == q["first"] and all(not x["errors"] for x in events[:-1]),
            "wrong first failure",
        )
    return {
        "y12": pin(root / "report.json"),
        "cases_per_install": 50,
        "qualification": pin(path),
        "eligible_for_y03": ok,
        "events": len(events),
        "first": q["first"],
        "candidate": "NOT_RUN" if ok else "BLOCKED",
    }


def state_result(out, p, ref, mode):
    folder = out / ("rust-y03-" + mode)
    if not ref["eligible_for_y03"]:
        require(
            not folder.exists() and not (out / ("rust-y03-" + mode + ".log")).exists(),
            "unqualified candidate",
        )
        return "BLOCKED"
    Y = runpy.run_path(str(HERE / "reference/check_y03.py"))
    case, selector = branch(mode)
    samples = list(Y["Q"]["prefixes"](case))
    rows, tickets, distinct, last = (156, 73, 39, 39) if case == "short" else (278, 274, 139, 4223)
    path = folder / "report.json"
    r = parse(read(path))
    require(
        r["workstation_exe"] == p["exe_sha256"]
        and r["case"] == case
        and r["selector"] == ("native" if selector == "native" else "stable-index-v1")
        and r["qualification"] == ref["qualification"]
        and r["reference"] == p["spec"]["y03"][mode]
        and r["checker"] == p["spec"]["tools"]["reference/check_y03.py"]
        and r["injected"] is False,
        "wrong candidate",
    )
    require(
        set(r["artifacts"]) == {x.name for x in folder.iterdir()} - {"report.json"}, "artifact list"
    )
    for name, h in r["artifacts"].items():
        file = folder / name
        require(
            file.stat().st_size == h["bytes"] and pin(file) == h["sha256"], "changed state evidence"
        )
    schedule = [(kind, start, end, n) for kind, start, end, points in Y["cases"](case) for n in points]
    ok = r["status"] == "PASS"
    count = r["events"]
    require(type(count) is int and 0 < count <= len(schedule) == rows, "event count")
    seen = {}
    commits = 0
    for i, (kind, start, end, n) in enumerate(schedule[:count]):
        event = parse(read(folder / f"event-{i:03}.json"))
        require(
            (event["index"], event["kind"], event["start"], event["end"], event["n"])
            == (i, kind, start, end, n),
            "wrong state sequence",
        )
        if not ok and i == count - 1:
            require(
                event["errors"] > 0
                and event["first"]
                and r["first"] == dict(kind=kind, start=start, end=end, n=n, **event["first"])
                and r["position"] == start,
                "wrong abort",
            )
            break
        require(
            event["errors"] == 0
            and event["first"] is None
            and event["argmax"] == event["expected_id"]
            and seen.setdefault(n, event["candidate"]) == event["candidate"],
            "state mismatch",
        )
        if n in samples:
            require(event["cold"]["errors"] == 0, "cold mismatch")
        commits += int(n == end)
    require(
        r["commits"] == commits and r["aborted"] is (not ok) and r["confirmed"] == count - int(not ok),
        "wrong commits",
    )
    if ok:
        require(
            count == rows
            and commits == tickets
            and r["position"] == last
            and len(seen) == r["distinct_positions"] == distinct
            and r["samples"] == samples
            and r["first"] is None
            and set(r["state_peaks"]) == set(Y["Z"]["STATE_KEYS"]),
            "incomplete candidate",
        )
    else:
        require(r["status"] == "FAIL", "invalid verdict")
    return r["status"]


def q8_frame(path):
    require(
        path.is_file() and not any(x.is_symlink() or x.is_junction() for x in (path, *path.parents)),
        "invalid capture path",
    )
    with path.open("rb") as stream:
        raw = stream.read((32 << 20) + 1)
    require(
        len(raw) <= 32 << 20 and raw.startswith(b"LFQ8:") and len(raw.splitlines()) == 1,
        "invalid Q8 frame",
    )
    return raw


def q8_result(folder, p):
    path = folder / "report.json"
    frame = folder / "capture.bin"
    require(
        {x.name for x in folder.iterdir()} == {"capture.bin", "report.json"}
        and frame.stat().st_size <= 32 << 20,
        "invalid Q8 evidence",
    )
    raw = q8_frame(frame)
    report = parse(read(path))
    require(
        report["exe"] == p["exe_sha256"]
        and report["checker"] == p["spec"]["tools"]["reference/workstation_q8.py"]
        and report["model"] == p["expected_model_id"]
        and report["frame"] == sha(raw)
        and report["status"] == "PASS",
        "foreign Q8 proof",
    )
    q = runpy.run_path(str(HERE / "reference/workstation_q8.py"))
    words, decoded = q["Q"]["oracle"]()
    data = parse(raw[5:])
    q["Q"]["compare_codes"](data, words, decoded)
    require(
        (report["blocks"], report["bytes"], report["experts"], report["checkpoints"])
        == (8192, 278528, 256, 4)
        and report["code_sha256"] == q["Q"]["CODES"]
        and report["layout"] == data["layout"]
        and report["resident"] == data["resident"]
        and report["fp32_resident"] == data["fp32_resident"]
        and report["generated"] == data["generated"]
        and len(data["generated"]) == 8
        and len(data["matvec"]) == 256
        and len(data["rows"]) == 4
        and report["cross_precision"]["route_sets"] == 32,
        "incomplete Q8 proof",
    )
    return report


def long_q8(base, folder, p):
    check = runpy.run_path(str(HERE / "reference/check_quant_long.py"))
    report = parse(read(folder / "report.json"))
    spec = p["spec"]
    plan = check["PLAN"]
    require(
        report["workstation_exe"] == p["exe_sha256"]
        and report["checker"] == spec["tools"]["reference/check_quant_long.py"],
        "wrong Y11 binary",
    )
    ends = report["summaries"]
    require(set(ends) == {"force", "greedy", "control"}, "missing Y11 branch")
    cross = report["fp32_vs_q8_forced"]
    require(
        cross["rows"] == 128
        and cross["route_sets"] == 1024
        and 0 <= cross["changed"] <= 1024
        and cross["changed_fraction"] == cross["changed"] / 1024
        and 0 <= cross["argmax_changes"] <= 128
        and np.isfinite(cross["max_abs_logits"])
        and cross["max_abs_logits"] >= 0,
        "invalid FP32 control",
    )
    for mode, item in ends.items():
        require(item["mode"] == mode, "swapped Y11 summary")
        seen = [
            (pred["position"], pred["id"], np.float32(pred["score"])) for pred in item["predictions"]
        ]
        check["validate_end"](item, seen)
    required = {f"{m}-{n}.npz" for m, n, cold in plan if cold}
    result = {}
    identity = None
    for key, selector in [("native", "native"), ("stable", "stable-index-v1")]:
        ref = check["reference"](base / "v015-y11-long-01" / ("q8-" + key), selector)
        r = report[selector]
        rows = r["rows"]
        failed = []
        errors = 0
        require(
            r["reference"] == ref["digest"] == spec["q8_long"][key]
            and r["selector"] == selector
            and len(rows) == r["cases"] == len(plan) == 261
            and set(r["fields"]) == set(check["FIELDS"]),
            "invalid Y11 reference or coverage",
        )
        current = [(row["candidate"], row["argmax"]) for row in rows]
        require(identity is None or current == identity, "different candidate streams")
        identity = current
        for row, source, (mode, n, cold) in zip(rows, ref["meta"]["rows"], plan, strict=True):
            require(
                (row["mode"], row["n"]) == (mode, n)
                and row["reference"] == source["sha256"]
                and ("a" in row) == cold
                and row["b"]["argmax"] == source["argmax"],
                "Y11 observation mismatch",
            )
            if mode != "prefix":
                require(ends[mode]["predictions"][n - 4096]["id"] == row["argmax"], "wrong feedback")
            bad = False
            for side in ["a", "b"] if cold else ["b"]:
                observation = row[side]
                count = observation["errors"]
                errors += count
                require(
                    type(count) is int
                    and count >= 0
                    and (observation["first"] is None) == (count == 0),
                    "invalid first difference",
                )
                bad |= count > 0 or observation["argmax"] != row["argmax"]
            if bad:
                failed.append(f"{mode}-{n}")
        require(
            failed == r["failed"]
            and r["passed"] == 261 - len(failed)
            and errors == sum(x["errors"] for x in r["fields"].values()),
            "hidden Y11 failures",
        )
        if failed:
            required.add(failed[0] + ".npz")
        result[key] = {"passed": r["passed"], "failed": failed}
    require(
        {x.name for x in folder.iterdir()} == required | {"report.json"}, "incomplete Y11 snapshots"
    )
    return {
        "selectors": result,
        "control": cross,
        "exit": int(any(r["failed"] for r in result.values())),
    }


def view_result(out, p):
    verifier = runpy.run_path(str(HERE / "reference/workstation_views.py"))
    return verifier["check"](parse(read(out / "y06.log")), p)


def norm_result(exe, base, out, p):
    folder = out / "y07-norm"
    report = parse(read(folder / "report.json"))
    require(
        report["exe"] == p["exe_sha256"]
        and report["reference"] == p["spec"]["norm_reference"]
        and report["checker"] == p["spec"]["tools"]["reference/workstation_norm.py"]
        and report["frame"] == pin(folder / "frame.bin"),
        "Y07 identity",
    )
    rc = subprocess.run(
        [
            sys.executable,
            "-I",
            "-X",
            "utf8",
            HERE / "reference/workstation_norm.py",
            exe,
            base,
            folder,
            "audit",
        ],
        cwd=ROOT,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1"),
        timeout=180,
        capture_output=True,
        check=False,
    )
    require(
        report["status"] in ("PASS", "FAIL")
        and rc.returncode == int(report["status"] == "FAIL")
        and rc.stdout.strip() == f"{report['status']} 34 35 450".encode(),
        "Y07 replay",
    )
    return {
        "status": report["status"],
        "stations": len(report["stations"]),
        "controls": len(report["controls"]),
        "calls": sum(x["calls"] for x in report["stations"].values()),
        "first": report["first"],
    }


def summarize(exe, base, out):
    p = parse(read(out / "plan.json"))
    require(p == discover(exe), "stale plan")
    root = out / "verify"
    pairs = list(root.glob("lf-*"))
    require(len(pairs) == 1, "not exactly one T00 pair")
    proof = A["audit"](pairs[0], out / "directory.json", exe)
    require(
        proof["exe"] == p["exe_sha256"] and proof["suite_id"] != p["suite_id"], "wrong child identity"
    )
    p1 = parse(read(out / "p1/report.json"))
    require(
        p1["status"] == "PASS"
        and len(p1["controls"]) == 6
        and len(p1["schedules"]) == 16
        and p1["samples"]["continuous"] == 117,
        "incomplete P1",
    )
    for name, h in p1["files"].items():
        require(Path(name).name == name and pin(out / "p1" / name) == h, "P1 attachment")
    envs = installs(out)
    require(envs == parse(read(out / "installs.json")), "install changed")
    refs = {mode: verify_refs(base, out, p["spec"], mode) for mode in BRANCHES}
    for mode, ref in refs.items():
        ref["candidate"] = state_result(out, p, ref, mode)
    modes = {}
    for mode, selector in [("native", "native"), ("stable", "stable-index-v1")]:
        path = base / "close-v0133-01/refs" / mode / "a" / mode / "reference.json"
        r = parse(read(out / (mode + ".json")))
        require(
            pin(path) == p["spec"][mode] == r["reference"]
            and r["exe"] == p["exe_sha256"]
            and r["selector"] == selector,
            "foreign result",
        )
        cases = parse(read(path))["cases"]
        require(
            len(cases) == r["cases"] == 50
            and [x["file"] for x in cases] == [x["file"] for x in r["rows"]],
            "coverage",
        )
        failed = sorted({x[0] for x in r["failures"]})
        require(failed == r["failed_cases"] and r["passed"] == 50 - len(failed), "hidden failures")
        modes[mode] = {
            "passed": r["passed"],
            "failed": failed,
            "differences": len(r["failures"]),
            "exit": int(bool(failed)),
        }
    files = {}
    norms = norm_result(exe, base, out, p)
    long_result = long_q8(base, out / "y11-long", p)
    size = 0
    for path in sorted(out.rglob("*")):
        require(not path.is_symlink() and not path.is_junction(), "indirect evidence")
        if not path.is_file() or path == out / "summary.json":
            continue
        size += path.stat().st_size
        require(size <= p["spec"]["evidence_bytes"] - (1 << 20), "evidence budget")
        files[path.relative_to(out).as_posix()] = (
            sha(q8_frame(path)) if path == out / "y11-short/capture.bin" else pin(path)
        )
    return {
        "suite_id": p["suite_id"],
        "location": str(out.resolve()),
        "exe": p["exe_sha256"],
        "runner": pin(Path(__file__)),
        "verify": proof,
        "p1": "PASS",
        "y11_long": long_result,
        "y07_norm": norms,
        "y06": view_result(out, p),
        "y11_short": q8_result(out / "y11-short", p),
        "references": refs,
        "selectors": modes,
        "files": files,
        "status": "FAIL"
        if norms["status"] != "PASS"
        or long_result["exit"]
        or any(x["exit"] for x in modes.values())
        or not all(x["candidate"] == "PASS" for x in refs.values())
        else "SUBSET_PASS",
        "t03": False,
        "release": False,
    }


def execute(exe, base, out):
    require(
        out.is_absolute() and not out.resolve().is_relative_to(ROOT) and not out.exists(),
        "fresh external directory required",
    )
    out.mkdir()
    p = discover(exe)
    save(out / "plan.json", p)
    print("PLAN", p["suite_id"], flush=True)
    model = ROOT / "models/Tiny-Qwen4"
    suite = out / "directory.json"
    save(
        suite,
        {
            "schema": 1,
            "scope": "verify",
            "profile": p["profile"],
            "model_dir": model.as_posix(),
            "inventory": (ROOT / "docs/tiny-qwen4-tensors.csv").as_posix(),
        },
    )
    tmp = out / "verify"
    tmp.mkdir()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1", TEMP=str(tmp), TMP=str(tmp))

    def run(name, args, timeout):
        require(pin(exe) == p["exe_sha256"], "changed executable")
        with (out / (name + ".log")).open("xb") as f:
            rc = subprocess.run(
                args, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=timeout
            ).returncode
        print(name, rc, flush=True)
        return rc

    require(
        run(
            "verify",
            [
                "powershell.exe",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                HERE / "verify.ps1",
                "-Suite",
                suite,
                "-Exe",
                exe,
            ],
            270,
        )
        == 0,
        "verification failed",
    )
    pairs = list(tmp.glob("lf-*"))
    require(len(pairs) == 1, "pair count")
    A["audit"](pairs[0], suite, exe)
    env.update(TEMP=str(out), TMP=str(out))
    py = [sys.executable, "-I", "-X", "utf8"]
    require(
        run("p1", py + [HERE / "reference/check_p1.py", "--out", out / "p1"], 300) == 0, "P1 failed"
    )
    require(run("y06", [exe, "lab", "y06", "views"], 120) == 0, "Y06 capture failed")
    view_result(out, p)
    norm_exit = run(
        "y07-norm",
        py + [HERE / "reference/workstation_norm.py", exe, base, out / "y07-norm", "run"],
        180,
    )
    require(norm_exit == int(parse(read(out / "y07-norm/report.json"))["status"] == "FAIL"), "Y07 exit")
    require(
        run("y11-short", py + [HERE / "reference/workstation_q8.py", exe, out / "y11-short"], 600) == 0,
        "Y11 short failed",
    )
    q8_result(out / "y11-short", p)
    qbase = base / "v015-y11-long-01"
    for selector, pin_value in p["spec"]["q8_long"].items():
        require(pin(qbase / ("q8-" + selector) / "reference.json") == pin_value, "changed Y11 source")
    long_exit = run(
        "y11-long",
        py
        + [
            HERE / "reference/check_quant_long.py",
            "--workstation",
            exe,
            "--native",
            qbase / "q8-native",
            "--stable",
            qbase / "q8-stable",
            "--out",
            out / "y11-long",
        ],
        900,
    )
    require(long_exit == long_q8(base, out / "y11-long", p)["exit"], "invalid Y11 exit")
    save(out / "installs.json", installs(out))
    codes = {}
    for mode in ("native", "stable"):
        ref = base / "close-v0133-01/refs" / mode / "a" / mode
        require(pin(ref / "reference.json") == p["spec"][mode], "wrong oracle")
        dest = out / ("y12-" + mode)
        require(
            run(
                "y12-" + mode,
                py
                + [
                    HERE / "reference/offline_replay.py",
                    out.parent / "a",
                    out.parent / "b",
                    ref,
                    dest,
                    "--mode",
                    mode,
                ],
                2400,
            )
            == 0,
            "rebuild failed",
        )
        for side in "ab":
            name = f"cold-{mode}-{side}"
            require(
                run(
                    name,
                    py
                    + [
                        HERE / "reference/check_offline_long.py",
                        dest / side / mode,
                        mode,
                        out / (name + ".json"),
                    ],
                    300,
                )
                == 0,
                "cold vs cached failed",
            )
    for mode in BRANCHES:
        source = base / "v017-z06-01" / ("b2-" + BRANCHES[mode])
        q = out / ("y03-" + mode)
        env["HF_HOME"] = str(out / ("hf-" + mode))
        rc = run(
            "y03-" + mode,
            py
            + [
                HERE / "reference/qualify_y03.py",
                "--reference",
                source,
                "--sha256",
                p["spec"]["y03"][mode],
                "--out",
                q,
            ],
            2400,
        )
        result = verify_refs(base, out, p["spec"], mode)
        require(rc == int(not result["eligible_for_y03"]), "qualification exit")
        if result["eligible_for_y03"]:
            key = "rust-y03-" + mode
            rc = run(
                key,
                py
                + [
                    HERE / "reference/check_y03.py",
                    "--workstation",
                    exe,
                    "--reference",
                    source,
                    "--qualification",
                    q,
                    "--sha256",
                    result["qualification"],
                    "--out",
                    out / key,
                ],
                960,
            )
            verdict = state_result(out, p, result, mode)
            require(rc == int(verdict == "FAIL"), "wrong state exit")
        else:
            print("BLOCKED rust-y03-" + mode, flush=True)
    # FP32 uses independent Y12 data even when the logical B stream is rejected.
    for mode in ("native", "stable"):
        ref = out / ("y12-" + mode) / "a" / mode
        codes[mode] = run(
            mode,
            py
            + [
                HERE / "reference/compare.py",
                "--exe",
                exe,
                "--model",
                model,
                "--reference",
                ref,
                "--report",
                out / (mode + ".json"),
            ],
            900,
        )
    result = summarize(exe, base, out)
    require(all(codes[k] == r["exit"] for k, r in result["selectors"].items()), "unconfirmed exit")
    save(out / "summary.json", result)
    return pin(out / "summary.json")


def audit(exe, base, out, seal):
    path = out / "summary.json"
    raw = read(path)
    require(sha(raw) == seal, "summary pin")
    r = parse(raw)
    require(r["location"] == str(out.resolve()), "relocated evidence")
    require(r == summarize(exe, base, out) and pin(path) == seal, "changed evidence")
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for key in ["exe", "base", "out"]:
        ap.add_argument(key, type=Path)
    ap.add_argument("--audit")
    args = ap.parse_args()
    try:
        paths = (args.exe, args.base, args.out)
        seal = args.audit if args.audit is not None else execute(*paths)
        r = audit(*paths, seal)
        print("AUDIT OK", seal, r["selectors"])
        sys.exit(int(r["status"] == "FAIL"))
    except Exception as e:
        print("INCOMPLETE", str(e), file=sys.stderr)
        sys.exit(4)
