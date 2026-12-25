"""Bounded, fresh-only workstation subset. Never publishes a formal T03 pass."""

import _winapi as win
import argparse
import hashlib
import json
import os
import platform
import runpy
import socket
import stat as fs_stat
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
A = runpy.run_path(str(HERE / "audit_verify.py"))
require, encode, read, parse = A["require"], A["encode"], A["read"], A["parse"]
SPEC = "517e2f1b563530f1f573a65b970077fee665368be9bbaec193b7d9dbdcf80365"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def pin(path):
    return sha(read(path))


class WorkstationExe:
    """One canonical path and one fingerprint for the whole invocation."""

    def __init__(self, path):
        self.path = Path(path).resolve()
        self.digest = None

    @classmethod
    def bind(cls, exe):
        return exe if isinstance(exe, cls) else cls(exe)

    def expect(self, digest):
        require(
            type(digest) is str and len(digest) == 64 and self.digest in (None, digest),
            "workstation executable fingerprint",
        )
        self.digest = digest

    def regular(self):
        why = "expected regular workstation executable: " + str(self.path)
        try:
            info = self.path.lstat()
        except (FileNotFoundError, NotADirectoryError) as err:
            raise ValueError(why) from err
        require(
            self.path.is_absolute()
            and self.path.suffix.lower() == ".exe"
            and fs_stat.S_ISREG(info.st_mode)
            and not (info.st_file_attributes & fs_stat.FILE_ATTRIBUTE_REPARSE_POINT),
            why,
        )

    def check(self):
        self.regular()
        self.expect(pin(self.path))
        return self.digest

    def invoke(self, call, *args, **kwargs):
        self.regular()
        # Deny writes/deletes to the EXE for the duration of the call, including
        # descendants spawned by PowerShell, Python station scripts or source capture.
        share_read, open_reparse_point = 1, 0x00200000
        handle = win.CreateFile(
            str(self.path), win.GENERIC_READ, share_read, 0, win.OPEN_EXISTING, open_reparse_point, 0
        )
        try:
            self.check()
            try:
                return call(*args, **kwargs)
            finally:
                self.check()
        finally:
            win.CloseHandle(handle)

    def run(self, args, **kwargs):
        if args[0] == self.path:
            kwargs["executable"] = self.path
        return self.invoke(subprocess.run, args, **kwargs)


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
    binary = WorkstationExe.bind(exe).check()
    require(
        sha(encode(spec)) == p["spec_sha256"] == SPEC and binary == p["exe_sha256"], "build or spec"
    )
    require(
        env["version"] == "0.2.8-dev.48.4"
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
    runpy.run_path(str(HERE / "workstation_matrix.py"))["order"](spec["cases"])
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
    exe = WorkstationExe.bind(exe)
    raw = exe.invoke(
        subprocess.check_output,
        [exe.path, "lab", "cuda", "plan"],
        executable=exe.path,
        cwd=ROOT,
        timeout=60,
    )
    p = parse(raw)
    exe.expect(p["exe_sha256"])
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
    exe = WorkstationExe.bind(exe)
    exe.expect(p["exe_sha256"])
    folder = out / "y07-norm"
    report = parse(read(folder / "report.json"))
    require(
        report["exe"] == p["exe_sha256"]
        and report["reference"] == p["spec"]["norm_reference"]
        and report["checker"] == p["spec"]["tools"]["reference/workstation_norm.py"]
        and report["frame"] == pin(folder / "frame.bin"),
        "Y07 identity",
    )
    rc = exe.run(
        [
            sys.executable,
            "-I",
            "-X",
            "utf8",
            HERE / "reference/workstation_norm.py",
            exe.path,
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


def station_report(out, p, key):
    folder = out / ("y07-" + key)
    r = parse(read(folder / "report.json"))
    require(
        r["workstation_exe"] == p["exe_sha256"]
        and r["reference"] == p["spec"][key + "_reference"]
        and r["status"] in ("PASS", "FAIL"),
        "invalid " + key + " identity",
    )
    require(
        set(r["artifacts"]) == {x.name for x in folder.iterdir()} - {"report.json"},
        "wrong station attachments",
    )
    for name, entry in r["artifacts"].items():
        path = folder / name
        require(
            path.stat().st_size == entry["bytes"] and pin(path) == entry["sha256"],
            "changed " + key + " evidence",
        )
    return r


def hc_result(base, out, p):
    r = station_report(out, p, "hc")
    folder = base / "v0113-hc-01/hc-ref"
    require(
        pin(folder / "reference.json") == r["reference"]
        and pin(folder / "cases.json")
        == parse(read(folder / "reference.json"))["artifacts"]["cases.json"]["sha256"],
        "HC source",
    )
    require(
        set(r["artifacts"]) == {"isolated.json", "chain.json", "intervention.json"}
        and set(r["stats"]) == {"isolated", "chain"}
        and [x["site"] for x in r["controls"]] == list(range(17)),
        "HC coverage",
    )
    for mode, stat in r["stats"].items():
        require(
            stat["cases"] == 153
            and stat["elements"] == 22896
            and len(parse(read(out / "y07-hc" / (mode + ".json")))["cases"]) == 153,
            "HC rows",
        )
    require(
        (r["status"] == "PASS") == all(x["first"] is None for x in r["stats"].values()), "HC verdict"
    )
    return {"status": r["status"], "stats": r["stats"], "controls": len(r["controls"])}


def rope_result(base, out, p):
    r = station_report(out, p, "rope")
    m = runpy.run_path(str(HERE / "reference/check_workstation_rope.py"))
    require(r["checker"] == p["spec"]["tools"]["reference/check_workstation_rope.py"], "RoPE checker")
    _, rows = m["inputs"](base)
    result = m["check"](read(out / "y07-rope/frame.bin"), rows)
    require(result["vectors"] == 352 and all(r[k] == v for k, v in result.items()), "RoPE replay")
    return result


def gdn_result(base, out, p):
    r = station_report(out, p, "gdn")
    folder = base / "v0110-gdn-01/gdn-reference"
    require(
        pin(folder / "reference.json") == r["reference"]
        and r["checker"] == p["spec"]["tools"]["reference/check_gdn.py"],
        "GDN source",
    )
    meta = parse(read(folder / "reference.json"))
    m = runpy.run_path(str(HERE / "reference/check_gdn.py"))
    target = out / "y07-gdn"
    expected = [
        (f"{kind}-{layer}", layer, mode) for kind, layer in m["G"]["CASES"] for mode in m["MODES"]
    ]
    require(
        0 < len(r["cases"]) <= len(expected) and (r["status"] == "PASS") == (r["first"] is None),
        "GDN verdict",
    )

    def frames(path):
        data = read(path)
        require(len(data) == m["FRAME"].itemsize * 39, "GDN frame length")
        return np.frombuffer(data, m["FRAME"])

    for i, entry in enumerate(r["cases"]):
        label, layer, mode = expected[i]
        receipt = entry["receipt"]
        source = folder / (label + ".f32")
        require(
            entry["case"] == label
            and receipt["layer"] == layer
            and receipt["mode"] == mode
            and receipt["rows"] == 39
            and receipt["model"] == p["expected_model_id"]
            and receipt["layout"] == m["Q"]["LAYOUT"]
            and receipt["chunks"] == ([3, 1, 4, 1, 30] if mode == "split" else [39]),
            "GDN schedule",
        )
        require(pin(source) == meta["artifacts"][source.name]["sha256"], "changed GDN baseline")
        original = frames(source)
        require(receipt["input"] == sha(m["payload"](original, mode)), "GDN operands")
        diff, stats = m["compare"](frames(target / f"{label}-{mode}.f32"), original)
        require(entry["first"] == diff and entry["stats"] == stats and len(stats) == 22, "GDN replay")
        if r["status"] == "PASS":
            require(not diff, "hidden GDN failure")
            if mode == "split":
                require(
                    pin(target / f"{label}-chain.f32") == pin(target / f"{label}-split.f32"),
                    "split drift",
                )
    if r["status"] == "PASS":
        require(
            len(r["cases"]) == 36 and len(r["controls"]) == 18 and len(r["artifacts"]) == 54,
            "GDN coverage",
        )
        for layer in m["G"]["LAYERS"]:
            name = f"formula-{layer}"
            original = frames(folder / (name + ".f32"))
            for mode in ("reverse", "drop"):
                diff, _ = m["compare"](frames(target / f"{name}-{mode}.f32"), original)
                m["fault"](mode, diff)
                require(
                    any(
                        x["case"] == name and x.get("first") == diff and x["receipt"]["mode"] == mode
                        for x in r["controls"]
                    ),
                    "wrong GDN control",
                )
            require(
                any(x["case"] == name and x.get("intervene_at") == 3 for x in r["controls"]),
                "missing isolation control",
            )
            m["check_isolation"](
                frames(target / f"{name}-isolated.f32"), frames(target / f"{name}-intervention.f32")
            )
    return {
        "status": r["status"],
        "cases": len(r["cases"]),
        "controls": len(r["controls"]),
        "first": r["first"],
    }


def qsa_result(base, out, p):
    import io
    import zipfile

    r = station_report(out, p, "qsa")
    m = runpy.run_path(str(HERE / "reference/check_qsa.py"))
    folder = base / "v019-y07-01/reference-v2"
    require(
        pin(folder / "reference.json") == r["reference"]
        and r["checker"] == p["spec"]["tools"]["reference/check_qsa.py"],
        "QSA identity",
    )
    meta = parse(read(folder / "reference.json"))
    require(len(r["cases"]) == len(r["artifacts"]) == 8 and r["masks"] == 8212, "QSA coverage")

    def arrays(path):
        data = read(path)
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            require(sum(i.file_size for i in z.infolist()) <= 8 << 20, "QSA budget")
        with np.load(io.BytesIO(data), allow_pickle=False) as a:
            require(len(a.files) == len(set(a.files)), "duplicate QSA field")
            return dict(a.items())

    first = None
    for i, (kind, layer) in enumerate(m["CASES"]):
        label = f"{kind}-{layer}"
        source = folder / (label + ".npz")
        require(pin(source) == meta["artifacts"][source.name]["sha256"], "changed QSA reference")
        frozen = arrays(source)
        refs = {
            n: {k.split("_", 1)[1]: v for k, v in frozen.items() if k.startswith(f"{n}_")}
            for n in m["POINTS"]
        }
        for j, mode in enumerate(("isolated", "chain")):
            row = r["cases"][2 * i + j]
            rec = row["receipt"]
            stats = {}
            initial = None
            require(
                (
                    row["case"],
                    row["mode"],
                    rec["layer"],
                    rec["mode"],
                    rec["model"],
                    rec["layout"],
                    rec["processed"],
                )
                == (label, mode, layer, mode, m["MODEL_ID"], m["LAYOUT"], 23 if not j else 2053),
                "wrong QSA stream",
            )
            got = arrays(out / "y07-qsa" / f"{label}-{mode}.npz")
            for n, event in zip(m["POINTS"], row["points"], strict=True):
                actual = {k: got.pop(f"{n}_{k}") for k in refs[n]}
                err = m["compare"](actual, refs[n], stats, not j)
                require(
                    event["n"] == n and event["first"] == err and event["rows"] == len(actual["rows"]),
                    "wrong QSA event",
                )
                if err and initial is None:
                    initial = {"case": label, "mode": mode, "n": n, **err}
            require(not got and stats == row["stats"] and len(stats) == 23, "QSA fields")
            if not j:
                require("mask" not in rec and row["faults"] == m["faults"](refs), "QSA controls")
            elif rec.get("mask") != m["mask_digest"](refs) and initial is None:
                initial = {
                    "case": label,
                    "mode": mode,
                    "field": "mask",
                    "expected": m["mask_digest"](refs),
                    "actual": rec.get("mask"),
                }
            require(initial == row["first"], "QSA first error")
            first = first or initial
    require(first == r["first"] and (first is None) == (r["status"] == "PASS"), "QSA status")
    return {"status": r["status"], "streams": 8, "masks": r["masks"], "first": first}


def stage_rows(base, p, key, path, name):
    root = base / path
    require(pin(root / "reference.json") == p["spec"][key + "_reference"], "stage manifest")
    item = parse(read(root / "reference.json"))["artifacts"][name]
    payload = read(root / name)
    require(len(payload) == item["bytes"] and sha(payload) == item["sha256"], "stage reference")
    return parse(payload)


def moe_result(base, out, p):
    r = station_report(out, p, "moe")
    m = runpy.run_path(str(HERE / "reference/check_moe_stages.py"))
    rows = stage_rows(base, p, "moe", "v0114-moe-01/moe-ref", "cases.json")
    require(len(rows) == 64 and len(r["artifacts"]) == 3, "MoE coverage")
    baseline = None
    faults = []
    for mode in ("isolated", "chain", "intervention"):
        sample = [m["sample"](row, mode != "chain") for row in rows]
        if mode == "intervention":
            for item in sample:
                if item["row"] == 5:
                    item["frozen"]["scale"] = [0.0]
        data = parse(read(out / "y07-moe" / (mode + ".json")))
        cases = data["cases"]
        require(
            data["receipt"]
            == {
                "model": p["expected_model_id"],
                "layout": m["Q"]["LAYOUT"],
                "input": sha(m["W"]["encode"](sample)),
            },
            "MoE receipt",
        )
        if mode != "intervention":
            require(m["compare"](cases, rows) == r["stats"][mode], "MoE replay")
            if mode == "isolated":
                baseline = cases
            elif r["stats"][mode]["first"] is None:
                faults = m["controls"](cases, rows)
        else:
            for before, after in zip(baseline, cases, strict=True):
                keys = {k for k in m["SHAPES"] if before["fields"][k] != after["fields"][k]}
                require(
                    (keys == {"shared"} and not any(after["fields"]["shared"]))
                    if before["row"] == 5
                    else not keys,
                    "MoE isolation",
                )
    require(
        faults == r["faults"]
        and (r["status"] == "PASS")
        == (len(faults) == 24 and all(x["first"] is None for x in r["stats"].values())),
        "MoE verdict",
    )
    return {"status": r["status"], "stats": r["stats"], "controls": len(faults)}


def ple_result(base, out, p):
    r = station_report(out, p, "ple")
    m = runpy.run_path(str(HERE / "reference/check_ple_stages.py"))
    data = stage_rows(base, p, "ple", "v0115-ple-01/ple-ref", "rows.json")
    require(set(data) == {"upstream", "formula"} and len(r["artifacts"]) == 12, "PLE coverage")
    _, table, _ = m["H"]["P"]["load"]()
    swapped = table.copy()
    swapped[:144] = np.concatenate((table[72:144], table[:72]))
    controls = {}
    heads = {}
    stats = {}
    for name, rows in data.items():
        baseline = None
        for mode, chunks in m["PLANS"].items():
            key = name + "-" + mode
            item = parse(read(out / "y07-ple" / (key + ".json")))
            actual = item["rows"]
            require(item["mode"] == mode and item["chunks"] == chunks and len(actual) == 10, "PLE plan")
            require(
                item["receipt"]
                == {
                    "model": p["expected_model_id"],
                    "layout": m["Q"]["LAYOUT"],
                    "input": sha(m["W"]["encode"](m["packet"](rows, mode))),
                },
                "PLE receipt",
            )
            detail = m["compare"](actual, rows)
            if mode in ("swap", "zero"):
                m["fault"](mode, detail["first"])
                controls[key] = detail["first"]
                for i, row in enumerate(actual):
                    if mode == "swap":
                        require(
                            row["rows"] == rows[i]["fields"]["rows"]
                            and np.array_equal(row["bits"], swapped[row["rows"]]),
                            "swapped table",
                        )
                    else:
                        require(row["window"] == m["zero_window"](i), "wrong zero token control")
                continue
            stats[key] = detail
            heads[key] = sha(np.array(actual[2]["bits"], dtype="<u2").tobytes())
            if mode == "chain":
                baseline = m["W"]["encode"](actual)
            if mode in ("cut9", "cut3"):
                require(m["W"]["encode"](actual) == baseline, "changed PLE history")
    require(stats == r["stats"] and controls == r["controls"] and heads == r["heads"], "PLE replay")
    require(
        (r["status"] == "PASS")
        == (
            all(x["first"] is None for x in stats.values()) and set(heads.values()) == {m["H"]["HEAD"]}
        ),
        "PLE verdict",
    )
    return {"status": r["status"], "plans": len(stats), "controls": len(controls)}


def head_result(base, out, p):
    r = station_report(out, p, "head")
    m = runpy.run_path(str(HERE / "reference/check_head.py"))
    folder = out / "y07-head"
    source = base / "v0116-head-01/head-ref"
    require(pin(source / "reference.json") == r["reference"], "head reference")
    meta = parse(read(source / "reference.json"))
    ref = {}
    n = m["N"]
    v = m["V"]
    require(
        (n, v) == (9, 248320) and len(r["artifacts"]) == 8 and set(r["results"]) == set(m["MODES"]),
        "head coverage",
    )
    for key, width in [("x", 32), ("hidden", 8), ("logits", v), ("embedding", v)]:
        name = key + ".f32"
        raw = read(source / name)
        require(sha(raw) == meta["artifacts"][name]["sha256"], "head reference data")
        ref[key] = np.frombuffer(raw, "<f4").reshape(n, width)
    for mode, item in r["results"].items():
        receipt = {
            "input": sha(m["W"]["encode"](m["packet"](mode, ref))),
            "model": p["expected_model_id"],
            "layout": m["Q"]["LAYOUT"],
            "stops": m["STOPS"],
            "mode": mode,
        }
        require(item["receipt"] == receipt, "head receipt")
        hidden = np.frombuffer(read(folder / (mode + "-hidden.f32")), "<f4").reshape(n, 8)
        logits = np.frombuffer(read(folder / (mode + "-logits.f32")), "<f4").reshape(n, v)
        require(np.isfinite(hidden).all() and np.isfinite(logits).all(), "nonfinite head data")
        stats = m["analyze"](mode, hidden, logits, ref)
        require(all(item[key] == value for key, value in stats.items()), "head replay")
        for i, (row, scores) in enumerate(zip(item["predictions"], logits, strict=True)):
            best = int(scores.argmax())
            require(
                row
                == {
                    "row": i,
                    "id": best,
                    "score": float(scores[best]),
                    "eos": best in m["STOPS"],
                    "stop_scores": scores[m["STOPS"]].tolist(),
                },
                "head predictions",
            )
    require(
        (r["status"] == "PASS")
        == all(r["results"][mode]["first"] is None for mode in ("isolated", "chain")),
        "head verdict",
    )
    return {
        "status": r["status"],
        "rows": n,
        "vocab": v,
        "controls": {k: r["results"][k]["first"] for k in ("embedding", "previous")},
    }


def stops_result(base, out, p):
    r = parse(read(out / "y07-stops.json"))
    require(
        r["model"] == p["expected_model_id"]
        and r["layout"] == "187b93f87f0f385e50ce3fb097314923b8d9cc6f6219a1cce80c0b8c1fa0f0f9"
        and r["input"] == p["spec"]["stops_reference"] == sha(b"LF-STOPS-V1"),
        "stop identity",
    )
    schedule = [(0, 0)] + [(step, eos) for eos in (248044, 248046) for step in (1, 4, 8)]
    rows = r["cases"]
    tokens = rows[0]["tokens"]
    require(len(tokens) == 8 and not set(tokens) & {248044, 248046}, "natural stop")
    for rec, (step, eos) in zip(rows, schedule, strict=True):
        n = step or 8
        expected = tokens[: step - 1] + [eos] if step else tokens
        require(
            (rec["step"], rec["id"], rec["stop"], rec["processed"], rec["forwards"])
            == (step, eos, "eos" if step else "length", 31 + n, 3 + n)
            and rec["tokens"] == expected,
            "stop feedback",
        )
        for i, (pred, token) in enumerate(zip(rec["predictions"], expected, strict=True)):
            require(
                type(token) is int
                and 0 <= token < 248320
                and pred["id"] == token
                and pred["position"] == 31 + i
                and np.isfinite(pred["score"])
                and (i + 1 == step or pred == rows[0]["predictions"][i]),
                "stop prefix",
            )
    require(
        r["error"] == "NONFINITE"
        and r["reason"] == "non-finite LM head at slot 248319"
        and r["position"] == 3,
        "head fault",
    )
    require(
        r["before"] == r["restored"] != r["retry"] == r["cold"]
        and all(len(bytes.fromhex(r[k])) == 32 for k in ("before", "retry")),
        "state recovery",
    )
    return {"status": "PASS", "cases": len(rows), "baseline": tokens, "retry": r["retry"]}


def replay_result(out, p):
    reference = parse(read(out / "y07-stops.json"))
    normal = reference["cases"][0]
    chunks = p["spec"]["replay_chunks"]
    require(chunks == [1, 4, 8, 32], "replay schedule")
    for c in chunks:
        cli = parse(read(out / f"y07-replay-{c}.log"))
        require(
            cli["backend"] == "rust-cpu-fp32"
            and cli["model_id"] == reference["model"]
            and cli["quant_layout_digest"] == reference["layout"],
            "replay model",
        )
        require(
            cli["generated_ids"] == normal["tokens"]
            and (cli["stop_reason"], cli["prompt_tokens"], cli["processed"], cli["forwards"])
            == ("length", 32, 39, 32 // c + 7),
            "replay schedule mismatch",
        )
        for x, y in zip(cli["predictions"], normal["predictions"], strict=True):
            require(
                type(x["id"]) is int
                and (x["id"], x["position"]) == (y["id"], y["position"])
                and np.float32(x["score"]).tobytes() == np.float32(y["score"]).tobytes(),
                "replay prediction",
            )
    return {"chunks": chunks, "steps": 8, "status": "PASS"}


def z05_result(out, p):
    path = HERE / "reference/check_dispatch.py"
    require(pin(path) == p["spec"]["tools"]["reference/check_dispatch.py"], "Z05 checker")
    m = runpy.run_path(str(path))
    data = [parse(x) for x in read(out / "z05.log").splitlines()]
    require(len(data) == 62, "dispatch frames")
    retries = [x for x in data if "retry" in x]
    require(
        retries == [{"retry": 8, "layout": k, "restored": 1} for k in m["LAYOUTS"]], "dispatch retry"
    )
    report = m["verify"]([x for x in data if "retry" not in x], m["parameters"]())
    require(report["batches"] == 60, "Z05 coverage")
    return {"status": "PASS", "retries": retries, "dispatch": report}


def z06_result(out, p):
    module = HERE / "reference/retention.py"
    require(pin(module) == p["spec"]["tools"]["reference/retention.py"], "retention oracle")
    m = runpy.run_path(str(module))
    results = {}
    for mode, line in zip(("short", "long"), read(out / "z06.log").splitlines(), strict=True):
        r = parse(line)
        plan = m["budget"](mode)
        w = plan["workspace_bytes"]
        d = plan["disk_bytes"]
        limits = [
            [w, d, d],
            [w - 1, d, d],
            [w, d - 1, d],
            [w, d, d - 1],
            [w, d, 0],
            [w - 1, 0, 0],
            [1 << 30, 2 << 30, 2**64 - 1],
        ]
        decisions = []
        for args in limits:
            try:
                m["admit"](plan, *args)
            except ValueError as e:
                decisions.append(str(e).split(":")[0])
            else:
                decisions.append("ADMIT")
        expected = {
            "mode": mode,
            "plan": plan,
            "limits": limits,
            "decisions": decisions,
            "full_exceeds": plan["full_pair_bytes"] > p["spec"]["evidence_bytes"],
        }
        require(
            json.dumps(r, sort_keys=True) == json.dumps(expected, sort_keys=True), "Z06 budget mismatch"
        )
        results[mode] = plan
    return {"status": "PASS", "plans": results, "checks": 14}


def z07_result(base, out, p, exe=None, env=None, *, files=None):
    import io

    if exe is not None:
        exe = WorkstationExe.bind(exe)
        exe.expect(p["exe_sha256"])
    root = base / "v019-y07-01/reference-v2"
    manifest = read(root / "reference.json")
    require(sha(manifest) == p["spec"]["qsa_reference"], "Z07 reference")
    artifacts = parse(manifest)["artifacts"]
    cases = [(f"{kind}-{layer}", layer) for kind in ("upstream", "formula") for layer in (3, 7)]
    require(
        type(artifacts) is dict and artifacts.keys() == {f"{case}.npz" for case, _ in cases},
        "Z07 reference attachments",
    )
    schedule = [(4, 8), (5, 8), (6, 8), (6, 9), (7, 8), (255, 256), (2051, 2052)]
    fields = {"start", "end", "layer", "input", "packed", "tail", "group", "selected", "rejected"}
    checks = 0
    controls = 0
    first = None

    def vector(words, length, label):
        require(
            type(words) is list
            and len(words) == length
            and all(type(x) in (int, float) for x in words),
            label + " shape or type",
        )
        try:
            a = np.asarray(words, dtype=np.float64)
        except OverflowError as err:
            raise ValueError(label + " nonfinite") from err
        require(np.isfinite(a).all(), label + " nonfinite")
        return a

    def rows(raw, stop, width, label):
        require(type(raw) is list and len(raw) == stop % 4, label + " row count")
        for row, index in zip(raw, range(stop - stop % 4, stop), strict=True):
            require(
                type(row) is list and len(row) == 2 and type(row[0]) is int and row[0] == index,
                label + " position",
            )
            yield index, row[1], vector(row[1], width, label)

    def selected_ids(ids, end):
        completed, tail = divmod(end, 4)
        if len(ids) != min(completed, 512) * 4 + tail or not all(
            type(x) is int and 0 <= x < end for x in ids
        ):
            return False
        chosen = set(ids)
        tail_start = end - tail
        if len(chosen) != len(ids) or not chosen.issuperset(range(tail_start, end)):
            return False
        # A valid selection is a union of whole groups and the tail, regardless of order.
        starts = {x - x % 4 for x in chosen if x < tail_start}
        return all(chosen.issuperset(range(start, start + 4)) for start in starts)

    def note(where, field, words, expected, bad, **row):
        nonlocal first
        if first is None and bad.any():
            index = int(bad.argmax())
            first = dict(
                where, field=field, index=index, observed=words[index],
                expected=expected[index].item(), **row,
            )

    def close(where, field, words, actual, expected, **row):
        expected = np.asarray(expected, dtype=np.float64)
        note(where, field, words, expected, np.abs(actual - expected) > 1e-5 + 1e-5 * np.abs(expected), **row)

    for case, layer in cases:
        name = case + ".npz"
        raw = read(root / name)
        attachment = artifacts[name]
        require(
            type(attachment) is dict
            and attachment.keys() == {"bytes", "sha256"}
            and type(attachment["bytes"]) is int
            and attachment["bytes"] == len(raw)
            and attachment["sha256"] == sha(raw),
            "changed Z07 input " + name,
        )
        with np.load(io.BytesIO(raw), allow_pickle=False) as a:
            inputs, keys, groups = (a[k] for k in ("inputs", "raw", "groups"))
            selected = {end: a[f"{end}_rows"] for end in dict.fromkeys(end for _, end in schedule)}
        require(
            all(
                v.dtype == np.dtype("<f4") and v.shape == shape and np.isfinite(v).all()
                for v, shape in ((inputs, (2053, 8)), (keys, (2053, 128)), (groups, (513, 128)))
            ),
            "Z07 reference shapes or types " + name,
        )
        require(
            all(
                v.dtype == np.dtype("<i8") and v.ndim == 1 and selected_ids(v.tolist(), end)
                for end, v in selected.items()
            ),
            "Z07 reference selected IDs " + name,
        )
        packet = inputs.tobytes()
        input_pin = sha(packet)
        path = out / f"z07-{case}.log"
        if exe is not None:
            with path.open("xb") as f:
                proc = exe.run(
                    [exe.path, "lab", "z07", "tails"],
                    input=bytes([layer]) + packet,
                    cwd=ROOT,
                    env=env,
                    stdout=f,
                    check=False,
                    timeout=150,
                )
            require(type(proc.returncode) is int and proc.returncode == 0, path.name + " child exit")
        capture = read(path)
        if files is not None:
            require(sha(capture) == files.get(path.name), path.name + " capture digest")
        lines = capture.splitlines()
        require(len(lines) == len(schedule), path.name + " frame count")
        # A mismatch never stops later structural checks or another capture.
        for frame, (line, (start, end)) in enumerate(zip(lines, schedule, strict=True), 1):
            label = f"{path.name}:{frame} "
            try:
                r = parse(line)
            except ValueError as err:
                raise ValueError(label + "invalid JSON: " + str(err)) from err
            require(type(r) is dict and r.keys() == fields, label + "frame fields")
            require(
                all(type(r[k]) is int for k in ("start", "end", "layer"))
                and (r["start"], r["end"], r["layer"], r["input"]) == (start, end, layer, input_pin),
                label + "tail schedule or input pin",
            )
            require(
                r["rejected"] == (["position", "rotated", "duplicate", "trig"] if start == 7 else []),
                label + "tail controls",
            )
            ids = r["selected"]
            require(type(ids) is list and selected_ids(ids, end), label + "selected IDs")
            where = {"evidence": path.name, "frame": frame, "layer": layer, "start": start, "end": end}
            for pos, words, actual in rows(r["packed"], start, 160, label + "packed"):
                close(where, "packed.key", words, actual[:128], keys[pos], position=pos)
                phase = np.float32(pos) * (
                    np.float32(1) / np.power(1e7, np.arange(8) / 8).astype("f4")
                )
                angles = np.tile(np.cos(phase), 2).tolist() + np.tile(np.sin(phase), 2).tolist()
                close(where, "packed.angle", words[128:], actual[128:], angles, position=pos)
            for pos, words, actual in rows(r["tail"], end, 128, label + "tail"):
                close(where, "tail", words, actual, keys[pos], position=pos)
            group = r["group"]
            close(where, "group", group, vector(group, 128, label + "group"), groups[end // 4 - 1])
            note(where, "selected", ids, selected[end], np.asarray(ids) != selected[end])
            checks += 1
            controls += len(r["rejected"])
    require(
        {path.name for path in out.glob("z07-*.log")} == {f"z07-{case}.log" for case, _ in cases},
        "Z07 capture attachments",
    )
    if exe is not None:
        print("z07", int(first is not None), flush=True)
    result = {"status": "FAIL" if first is not None else "PASS", "checks": checks, "controls": controls}
    if first is not None:
        result["first"] = first
    return result


def mapping_faults(out, p, create=False):
    script = HERE / "reference/workstation_view_faults.py"
    require(pin(script) == p["spec"]["tools"]["reference/workstation_view_faults.py"], "mapping tool")
    result = runpy.run_path(str(script))["exercise"](parse(read(out / "y06.log")), p)
    target = out / "view-faults.json"
    if create:
        save(target, result)
    require(parse(read(target)) == result, "mapping proofs")
    return {"status": result["status"], "count": result["rejected"], "stage": result["stage"]}


def all_rows(out, p):
    script = HERE / "reference/workstation_rows.py"
    require(pin(script) == p["spec"]["tools"]["reference/workstation_rows.py"], "row oracle")
    return runpy.run_path(str(script))["verify"](
        read(out / "all-rows.log"), p, stops_result(None, out, p)["baseline"]
    )


def summarize(exe, base, out, history):
    exe = WorkstationExe.bind(exe)
    p = parse(read(out / "plan.json"))
    exe.expect(p["exe_sha256"])
    require(p == discover(exe), "stale plan")
    root = out / "verify"
    pairs = list(root.glob("lf-*"))
    require(len(pairs) == 1, "not exactly one T00 pair")
    proof = A["audit"](pairs[0], out / "directory.json", exe.path)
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
    hc_proof = hc_result(base, out, p)
    rope_proof = rope_result(base, out, p)
    gdn_proof = gdn_result(base, out, p)
    qsa_proof = qsa_result(base, out, p)
    moe_proof = moe_result(base, out, p)
    ple_proof = ple_result(base, out, p)
    head_proof = head_result(base, out, p)
    tail_proof = runpy.run_path(str(HERE / "reference/workstation_native_tail.py"))["verify"](
        out / "native-tail", p
    )
    stops_proof = stops_result(base, out, p)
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
    summary = {
        "suite_id": p["suite_id"],
        "directory": batches()["identity"](out),
        "history": history,
        "attempt": len(history) + 1,
        "location": str(out.resolve()),
        "exe": p["exe_sha256"],
        "runner": pin(Path(__file__)),
        "verify": proof,
        "p1": "PASS",
        "y11_long": long_result,
        "y07_hc": hc_proof,
        "y07_rope": rope_proof,
        "y07_gdn": gdn_proof,
        "y07_qsa": qsa_proof,
        "y07_moe": moe_proof,
        "y07_ple": ple_proof,
        "y07_head": head_proof,
        "y07_stops": stops_proof,
        "bad_source": runpy.run_path(str(HERE / "reference/workstation_sources.py"))["check"](
            parse(read(out / "bad-source.json")), ROOT / "models/Tiny-Qwen4", p
        ),
        "view_faults": mapping_faults(out, p),
        "all_rows": all_rows(out, p),
        "mapped_execution": runpy.run_path(str(HERE / "reference/workstation_mapped.py"))["verify"](
            read(out / "mapped-execution.log"), p
        ),
        "retention_io": runpy.run_path(str(HERE / "reference/workstation_retention_io.py"))["verify"](
            out
        ),
        "native_tail": tail_proof,
        "z05": z05_result(out, p),
        "z07": z07_result(base, out, p, files=files),
        "z06": z06_result(out, p),
        "y07_replay": replay_result(out, p),
        "y07_subset": {
            "stations": {
                k: v["status"]
                for k, v in zip(
                    ("norm", "hc", "rope", "gdn", "qsa", "moe", "ple", "head", "stops"),
                    (
                        norms,
                        hc_proof,
                        rope_proof,
                        gdn_proof,
                        qsa_proof,
                        moe_proof,
                        ple_proof,
                        head_proof,
                        stops_proof,
                    ),
                    strict=True,
                )
            },
            "formal_t02": False,
        },
        "y07_norm": norms,
        "y06": view_result(out, p),
        "y11_short": q8_result(out / "y11-short", p),
        "references": refs,
        "selectors": modes,
        "files": files,
        "status": "FAIL"
        if tail_proof["status"] != "PASS"
        or norms["status"] != "PASS"
        or stops_proof["status"] != "PASS"
        or head_proof["status"] != "PASS"
        or ple_proof["status"] != "PASS"
        or moe_proof["status"] != "PASS"
        or qsa_proof["status"] != "PASS"
        or gdn_proof["status"] != "PASS"
        or rope_proof["status"] != "PASS"
        or hc_proof["status"] != "PASS"
        or long_result["exit"]
        or any(x["exit"] for x in modes.values())
        or not all(x["candidate"] == "PASS" for x in refs.values())
        else "SUBSET_PASS",
        "t03": False,
        "release": False,
    }
    cells = runpy.run_path(str(HERE / "workstation_matrix.py"))["matrix"](p["spec"]["cases"], summary)
    summary["matrix"] = cells
    if any(row["status"] != "PASS" for row in cells.values()):
        summary["status"] = "FAIL"
    exe.check()
    return summary


def batches():
    return runpy.run_path(str(HERE / "workstation_batches.py"))


def execute(exe, base, out, history):
    binary = WorkstationExe.bind(exe)
    exe = binary.path
    require(
        out.is_absolute() and not out.resolve().is_relative_to(ROOT) and not out.exists(),
        "fresh external directory required",
    )
    p = discover(binary)
    out.mkdir()
    batch = batches()
    initial = batch["identity"](out)
    require(all(item["suite_id"] == p["suite_id"] for item in history), "changed rerun environment")
    batch["recheck"](history)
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
        with (out / (name + ".log")).open("xb") as f:
            rc = binary.run(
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
    source = runpy.run_path(str(HERE / "reference/workstation_sources.py"))
    rows = binary.invoke(source["capture"], exe, model, env)
    save(out / "bad-source.json", rows)
    source["check"](rows, model, p)
    print("bad-source", 0, flush=True)
    env.update(TEMP=str(out), TMP=str(out))
    py = [sys.executable, "-I", "-X", "utf8"]
    require(
        run("p1", py + [HERE / "reference/check_p1.py", "--out", out / "p1"], 300) == 0, "P1 failed"
    )
    require(run("y06", [exe, "lab", "y06", "views"], 120) == 0, "Y06 capture failed")
    view_result(out, p)
    mapping_faults(out, p, True)
    print("view-faults", 0, flush=True)
    norm_exit = run(
        "y07-norm",
        py + [HERE / "reference/workstation_norm.py", exe, base, out / "y07-norm", "run"],
        180,
    )
    require(norm_exit == int(parse(read(out / "y07-norm/report.json"))["status"] == "FAIL"), "Y07 exit")
    hc_exit = run(
        "y07-hc",
        py
        + [
            HERE / "reference/check_hc.py",
            "--workstation",
            exe,
            "--reference",
            base / "v0113-hc-01/hc-ref",
            "--sha256",
            p["spec"]["hc_reference"],
            "--out",
            out / "y07-hc",
        ],
        600,
    )
    require(hc_exit == int(hc_result(base, out, p)["status"] == "FAIL"), "HC exit")
    rope_exit = run(
        "y07-rope",
        py + [HERE / "reference/check_workstation_rope.py", exe, base, out / "y07-rope"],
        600,
    )
    require(rope_exit == int(rope_result(base, out, p)["status"] == "FAIL"), "RoPE exit")
    gdn_exit = run(
        "y07-gdn",
        py
        + [
            HERE / "reference/check_gdn.py",
            "--workstation",
            exe,
            "--reference",
            base / "v0110-gdn-01/gdn-reference",
            "--sha256",
            p["spec"]["gdn_reference"],
            "--out",
            out / "y07-gdn",
        ],
        600,
    )
    require(gdn_exit == int(gdn_result(base, out, p)["status"] == "FAIL"), "GDN exit")
    qsa_exit = run(
        "y07-qsa",
        py
        + [
            HERE / "reference/check_qsa.py",
            "--workstation",
            exe,
            "--reference",
            base / "v019-y07-01/reference-v2",
            "--sha256",
            p["spec"]["qsa_reference"],
            "--out",
            out / "y07-qsa",
        ],
        600,
    )
    require(qsa_exit == int(qsa_result(base, out, p)["status"] == "FAIL"), "qsa exit")
    moe_exit = run(
        "y07-moe",
        py
        + [
            HERE / "reference/check_moe_stages.py",
            "--workstation",
            exe,
            "--reference",
            base / "v0114-moe-01/moe-ref",
            "--sha256",
            p["spec"]["moe_reference"],
            "--out",
            out / "y07-moe",
        ],
        600,
    )
    require(moe_exit == int(moe_result(base, out, p)["status"] == "FAIL"), "moe exit")
    ple_exit = run(
        "y07-ple",
        py
        + [
            HERE / "reference/check_ple_stages.py",
            "--workstation",
            exe,
            "--reference",
            base / "v0115-ple-01/ple-ref",
            "--sha256",
            p["spec"]["ple_reference"],
            "--out",
            out / "y07-ple",
        ],
        600,
    )
    require(ple_exit == int(ple_result(base, out, p)["status"] == "FAIL"), "ple exit")
    head_exit = run(
        "y07-head",
        py
        + [
            HERE / "reference/check_head.py",
            "--workstation",
            exe,
            "--reference",
            base / "v0116-head-01/head-ref",
            "--sha256",
            p["spec"]["head_reference"],
            "--out",
            out / "y07-head",
        ],
        600,
    )
    require(head_exit == int(head_result(base, out, p)["status"] == "FAIL"), "head exit")
    with (out / "y07-stops.json").open("xb") as stream:
        stops_exit = binary.run(
            [exe, "lab", "y07", "stops"],
            input=b"LF-STOPS-V1",
            cwd=ROOT,
            env=env,
            stdout=stream,
            timeout=600,
            check=False,
        ).returncode
    print("y07-stops", stops_exit, flush=True)
    require(stops_exit == 0, "stops exit")
    stops_result(base, out, p)
    prompt = ",".join(str(42 + 17 * i) for i in range(32))
    for c in p["spec"]["replay_chunks"]:
        require(
            run(
                f"y07-replay-{c}",
                [
                    exe,
                    "tiny",
                    "infer",
                    "--model-dir",
                    model,
                    "--ids",
                    prompt,
                    "--chunk-size",
                    str(c),
                    "--max-new-tokens",
                    "8",
                ],
                150,
            )
            == 0,
            "replay child",
        )
    replay_result(out, p)
    require(run("z06", [exe, "lab", "z06", "retention"], 600) == 0, "z06 exit")
    z06_result(out, p)
    require(run("z05", [exe, "lab", "z05", "dispatch"], 600) == 0, "z05 exit")
    z05_result(out, p)
    z07_result(base, out, p, binary, env)
    # Run the bounded diagnostic even when Z07 observed FAIL; the matrix qualifies it.
    require(
        run(
            "native-tail",
            py + [HERE / "reference/workstation_native_tail.py", exe, out / "native-tail"],
            600,
        )
        == 0,
        "native tail capture",
    )
    tail_check = runpy.run_path(str(HERE / "reference/workstation_native_tail.py"))["verify"](
        out / "native-tail", p
    )
    print("tail selectors", {k: v["status"] for k, v in tail_check["selectors"].items()}, flush=True)
    runpy.run_path(str(HERE / "reference/workstation_retention_io.py"))["run"](out, env)
    print("retention-io", 0, flush=True)
    require(run("mapped-execution", [exe, "lab", "y06", "mapped"], 600) == 0, "mapped exit")
    runpy.run_path(str(HERE / "reference/workstation_mapped.py"))["verify"](
        read(out / "mapped-execution.log"), p
    )
    require(run("all-rows", [exe, "lab", "t02", "rows"], 600) == 0, "row diagnostics")
    all_rows(out, p)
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
    result = summarize(binary, base, out, history)
    require(initial == result["directory"], "replaced output")
    batch["guard"](out, result)
    batch["recheck"](history)
    require(all(codes[k] == r["exit"] for k, r in result["selectors"].items()), "unconfirmed exit")
    save(out / "summary.json", result)
    return batch["digest"](out / "summary.json")


def audit_one(exe, base, out, seal):
    exe = WorkstationExe.bind(exe)
    path = out / "summary.json"
    batch = batches()
    r = batch["sealed_summary"](path, seal)
    exe.expect(r["exe"])
    require(r["location"] == str(out.resolve()), "relocated evidence")
    batch["guard"](out, r)
    require(type(r["history"]) is list and len(r["history"]) <= 16, "history size")
    rebuilt = summarize(exe, base, out, r["history"])
    require(
        json.dumps(r, sort_keys=True, allow_nan=False)
        == json.dumps(rebuilt, sort_keys=True, allow_nan=False)
        and batch["digest"](path) == seal,
        "changed evidence",
    )
    batch["guard"](out, r)
    return r


def audit(exe, base, out, seal, *, report=False):
    exe = WorkstationExe.bind(exe)
    batch = batches()
    result = audit_one(exe, base, out, seal)
    prior = []

    def check_parent(path, h):
        parent = audit_one(exe, base, path, h)
        prior.append((h, parent))
        return parent

    chain = batch["history"](result["history"], result["suite_id"], check_parent)
    decision = runpy.run_path(str(HERE / "workstation_t09.py"))["decision"]([*prior, (seal, result)])
    batch["recheck"](chain)
    batch["entry"](out, seal, result)
    return (result, decision) if report else result


def run_or_repeat(exe, base, out, parent):
    exe = WorkstationExe.bind(exe)
    chain = []
    if parent:
        old, seal = Path(parent[0]), parent[1]
        prior = audit(exe, base, old, seal)
        chain = prior["history"] + [batches()["entry"](old, seal, prior)]
        require(len(chain) <= 16, "rerun chain full")
        require(
            all(not out.resolve().is_relative_to(Path(x["directory"]["path"])) for x in chain),
            "nested rerun",
        )
    return execute(exe, base, out, chain)


def main(argv=None):
    ap = argparse.ArgumentParser()
    for key in ["exe", "base", "out"]:
        ap.add_argument(key, type=Path)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--audit")
    group.add_argument("--t09", metavar="PIN")
    group.add_argument("--rerun", nargs=2, metavar=("PRIOR_JOB", "PIN"))
    group.add_argument("--revoke", nargs=2, metavar=("PIN", "REASON"))
    args = ap.parse_args(argv)
    try:
        exe = WorkstationExe.bind(args.exe)
        paths = (exe, args.base, args.out)
        if args.t09 is not None:
            _, decision = audit(*paths, args.t09, report=True)
            print(json.dumps(decision, sort_keys=True, allow_nan=False))
            sys.exit(decision["exit"])
        if args.revoke:
            seal, reason = args.revoke
            plan = discover(exe)
            require(not args.out.resolve().is_relative_to(ROOT), "foreign revocation")
            batches()["revoke"](args.out, seal, plan, reason)
            print("REVOKED", seal)
            sys.exit(0)
        seal = args.audit if args.audit is not None else run_or_repeat(*paths, args.rerun)
        r, decision = audit(*paths, seal, report=True)
        print("T09", decision["counts"], "FLAKY", decision["flaky"])
        print("AUDIT OK", seal, r["selectors"])
        sys.exit(decision["exit"])
    except Exception as e:
        print("INCOMPLETE", str(e), file=sys.stderr)
        sys.exit(4)


if __name__ == "__main__":
    main()