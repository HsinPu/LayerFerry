"""Joint Tiny diagnostics; still not formal admission, even if the experiment matches."""

import argparse
import io
import json
import os
import runpy
import struct
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
T = runpy.run_path(str(HERE / "qsa_native_trace.py"))
W = runpy.run_path(str(HERE.parent / "workstation_matrix.py"))
READ, SHA, WRITE, ENCODE, NEED = (T[k] for k in ("read", "sha", "write", "encode", "need"))
INPUT_PATHS = T["INPUT_PATHS"]
POLICY = "cpu-window-msvc-v1"
MODES = ("native", "stable")
MODEL = "74bfd7f35cdb65070ed6c61a334c56d3e4fc4e198c0ef1f3f853234771e39805"
LAYOUT = "187b93f87f0f385e50ce3fb097314923b8d9cc6f6219a1cce80c0b8c1fa0f0f9"
STABLE_FP32 = "6e536ccc53afdf686653bf0b39f11b388c0518d20a5c1b9aab47a21082d3e7cd"
STABLE_Q8 = "fdec9637c91c659556c06dfbce8aa61cea239d30d2ff4164fddcb9377eb3d501"
ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "HF_HUB_OFFLINE": "1"}


def packet(ids, chunk, limit, extent):
    return (
        struct.pack("<8s4I", b"LFQWIN1:", len(ids), chunk, limit, extent)
        + np.asarray(ids, dtype="<u4").tobytes()
    )


def launch(exe, command, data):
    return subprocess.run(
        [exe, "lab", "qsa", command],
        input=data,
        capture_output=True,
        check=False,
        timeout=180,
        cwd=T["ROOT"],
        env=ENV,
    )


def observe(exe, ids, chunk, limit=0, extent=None):
    data = packet(ids, chunk, limit, extent or 0)
    proc = launch(exe, "window-infer" if extent is None else "window-cold", data)
    NEED(
        proc.returncode == 0 and not proc.stderr and len(proc.stdout) < (8 << 20),
        "window observation exit " + str(proc.stderr[:180]),
    )
    packet_out = json.loads(proc.stdout)
    NEED(packet_out["policy"] == POLICY and packet_out["input"] == SHA(data), "window receipt")
    out = packet_out["run"]
    gen = out["generated_ids"]
    n = len(ids) + max(0, len(gen) - 1)
    pred = out["predictions"]
    NEED(
        out["model_id"] == MODEL
        and out["quant_layout_digest"] == LAYOUT
        and len(gen) <= limit
        and out["processed"] == n
        and out["forwards"] == (len(ids) + chunk - 1) // chunk + max(0, len(gen) - 1)
        and out["trace"]["position"] == n - 1
        and out["logits_count"] == 248320
        and [x["position"] for x in pred] == list(range(len(ids) - 1, n))
        and (not gen or gen == [x["id"] for x in pred]),
        "window schedule or identity",
    )
    t = out["trace"]
    scores = np.asarray(out["logits"], dtype="<f4")
    NEED(
        scores.shape == (248320,) and np.isfinite(scores).all() and len(t["layers"]) == 8,
        "missing window fields",
    )
    NEED(
        (int(scores.argmax()), float(scores.max()))
        == (pred[-1]["id"], float(np.float32(pred[-1]["score"]))),
        "window argmax",
    )
    values = {"ple_rows": t["ple_rows"], "hidden": t["hidden"], "logits": scores}
    for j, stage in enumerate(t["layers"]):
        values.update({f"{j}_{k}": v for k, v in stage.items()})
    return values, out, SHA(proc.stdout)


def arrays(path, pin):
    raw = READ(path, 16 << 20)
    NEED(SHA(raw) == pin, "reference changed: " + path.name)
    return np.load(io.BytesIO(raw), allow_pickle=False)


def measure_fp32(exe, base, q):
    pin = T["PINS"]["fp32"][1]
    paths = [base / INPUT_PATHS[f"fp32-{mode}"] for mode in MODES]
    manifests = []
    for path, tag in zip(paths, (pin, STABLE_FP32), strict=True):
        raw = READ(path / "reference.json", 1 << 20)
        NEED(SHA(raw) == tag, "FP32 manifest")
        manifests.append(json.loads(raw)["cases"])
    NEED(all(len(x) == 50 for x in manifests), "FP32 coverage")
    rows = []
    for a, b in zip(*manifests, strict=True):
        keys = ("file", "prompt", "chunk", "generated", "next_id")
        NEED(all(a[k] == b[k] for k in keys), "different FP32 inputs")
        name = a["file"]
        ids = a["prompt"]
        expected = a["generated"]
        vb, out, db = observe(exe, ids, a["chunk"], len(expected))
        cold = ids + expected[:-1]
        va, _, da = observe(exe, cold, 512, extent=len(cold))
        row = {"case": name, "digests": [da, db]}
        for path, item, mode in zip(paths, (a, b), MODES, strict=True):
            detail = {}
            with arrays(path / name, item["sha256"]) as target:
                NEED(va.keys() == vb.keys() == set(q["FIELDS"]), "FP32 observation fields")
                for side, v in (("a", va), ("b", vb)):
                    d = q["compare_fields"](v, {k: target[f"{side}_{k}"] for k in v}, {})
                    d["ok"] = not d["errors"] and int(v["logits"].argmax()) == item["next_id"]
                    detail[side] = d
            detail["generated_match"] = out["generated_ids"] == item["generated"]
            scores = np.asarray([p["score"] for p in out["predictions"]], dtype="<f4")
            target_scores = np.asarray(item["scores"], dtype="<f4")
            detail["scores_match"] = not expected or (
                scores.shape == target_scores.shape
                and bool(np.allclose(scores, target_scores, atol=1e-5, rtol=1e-5))
            )
            row[mode] = detail
        rows.append(row)
    summary = {}
    for mode in MODES:
        bad = [
            r["case"]
            for r in rows
            if not all(
                (
                    r[mode]["a"]["ok"],
                    r[mode]["b"]["ok"],
                    r[mode]["generated_match"],
                    r[mode]["scores_match"],
                )
            )
        ]
        summary[mode] = {"cases": len(rows), "passed": len(rows) - len(bad), "failed": bad}
    return {"summary": summary, "rows": rows}


def measure_q8(exe, base, q):
    refs = [
        q["reference"](base / INPUT_PATHS[f"q8-{mode}"], selector)
        for mode, selector in zip(MODES, ("native", "stable-index-v1"), strict=True)
    ]
    NEED([r["digest"] for r in refs] == [T["PINS"]["q8"][1], STABLE_Q8], "Q8 input pins")
    index = 0
    seen = {key: [] for key in ("force", "greedy", "control")}
    emitted = {}
    with subprocess.Popen(
        [exe, "lab", "qsa", "window-q8"], cwd=T["ROOT"], env=ENV, stdout=subprocess.PIPE
    ) as child:
        timer = threading.Timer(660, child.kill)
        timer.start()
        try:
            while line := child.stdout.readline(3 << 20):
                NEED(line.endswith(b"\n"), "Q8 frame truncated or too large")
                tag, payload = line.rstrip().split(b":", 1)
                item = json.loads(payload)
                if tag == b"LFEND":
                    mode = item["mode"]
                    NEED(mode in seen and mode not in emitted, "duplicate Q8 completion")
                    q["validate_end"](item, seen[mode])
                    emitted[mode] = item["forwards"]
                    continue
                NEED(tag == b"LFROW" and index < len(q["ORDER"]), "unknown Q8 frame")
                kind, n = q["ORDER"][index]
                NEED((item["mode"], item["trace"]["position"] + 1) == (kind, n), "Q8 coverage")
                got = q["unpack"](item)
                if kind in seen:
                    pred = int(got["logits"].argmax())
                    seen[kind].append((n - 1, pred, got["logits"][pred]))
                if kind != "control":
                    for ref in refs:
                        q["compare_point"](ref, index, got, SHA(payload))
                index += 1
            NEED(
                child.wait() == 0 and index == len(q["ORDER"]) and set(emitted) == set(seen),
                "Q8 child exit or count",
            )
        finally:
            timer.cancel()
            if child.poll() is None:
                child.kill()
    for ref in refs:
        NEED(SHA(READ(ref["path"] / "reference.json", 1 << 20)) == ref["digest"], "Q8 manifest changed")
    rows = {mode: ref["report"] for mode, ref in zip(MODES, refs, strict=True)}
    NEED(all(len(r["rows"]) == 261 for r in rows.values()), "missing Q8 comparisons")
    return {"observations": index, "forwards": emitted, "reports": rows}


def measure_y03(exe, base, q):
    seal = T["PINS"]["y03"][1]
    root = base / INPUT_PATHS["y03-native"]
    raw = READ(root / "qualification.json", 256 << 10)
    NEED(SHA(raw) == seal, "Y03 reference pin")
    proof = json.loads(raw)
    NEED(
        proof["selector"] == "native" and proof["status"] == "FAIL" and proof["first"]["n"] == 2052,
        "wrong Y03 proof",
    )
    observed = {}
    ids = [(17 * j + 42) % 8192 for j in range(2052)]
    for side, end, name in (("cold", 2052, "a-2052.npz"), ("interior", 2560, "first-difference.npz")):
        got, _, digest = observe(exe, ids, 512, extent=end)
        with arrays(root / name, proof["artifacts"][name]["sha256"]) as a:
            observed[side] = {
                "extent": end,
                "digest": digest,
                **q["compare_fields"](got, {k: a[k] for k in got}, {}),
            }
            observed[side]["selected"] = {
                str(layer): T["group_set"](np.asarray(got[f"{layer}_selected_rows"]), 2052).tolist()
                for layer in (3, 7)
            }
    return {
        "scope": "diagnostic-not-qualified",
        "unchanged_proof": seal,
        "first": proof["first"],
        "observed": observed,
        "candidate_membership_changes": {
            layer: sorted(
                set(observed["interior"]["selected"][layer]) - set(observed["cold"]["selected"][layer])
            )
            for layer in ("3", "7")
        },
    }


def measure_tail(exe, base, out):
    lab = runpy.run_path(str(HERE / "workstation_native_tail.py"))
    parent = base / INPUT_PATHS["native-tail"]
    sources = lab["sources"](parent)
    folder = out / "tail"
    folder.mkdir()
    for name, pin in lab["PINS"].items():
        raw = READ(parent / (name + ".json"), 512 << 10)
        NEED(SHA(raw) == pin, "changed tail reference")
        WRITE(folder / (name + ".json"), raw)
    data = lab["packet"](sources["native"])
    controls = []
    for name, offset in (
        ("base", 16),
        ("axes", 20),
        ("precision", 24),
        ("layer", 32),
        ("padding", 43),
        ("key", 28 + 5144 + 15),
        ("angle", 28 + 5144 + 12 + 512 + 3),
    ):
        bad = bytearray(data)
        bad[offset] ^= 64
        p = launch(exe, "window-tail", bad)
        NEED(
            p.returncode == 2 and not p.stdout and json.loads(p.stderr)["argument"] == "stdin",
            "tail control " + name,
        )
        controls.append(name)
    p = launch(exe, "window-tail", data)
    NEED(p.returncode == 0 and not p.stderr, "window-tail failed " + str(p.stderr[:200]))
    WRITE(folder / "candidate.json", p.stdout)
    WRITE(folder / "controls.json", ENCODE(controls))
    return lab["verify"](folder, {"expected_model_id": MODEL})


def controls(exe):
    data = packet([42], 512, 0, 0)
    for cmd, bad in (
        ("window-infer", b""),
        ("window-infer", data + b"x"),
        ("window-infer", data[:-1]),
        ("window-infer", packet([248320], 512, 0, 0)),
        ("window-infer", packet([42], 513, 0, 0)),
        ("window-infer", packet([42], 512, 0, 1)),
        ("window-cold", packet([42], 512, 0, 2560)),
    ):
        p = launch(exe, cmd, bad)
        NEED(p.returncode == 2 and not p.stdout, "input rejected before publication")
    return 7


PARTS = ("fp32", "q8", "y03", "tail")
TAIL_PARTS = ("native", "stable", "candidate", "controls")


def attachments(out, result):
    tail = out / "tail"
    NEED(tail.is_dir() and not tail.is_symlink() and not tail.is_junction(), "tail evidence directory")
    files = {}
    for key in PARTS:
        name = f"{key}.json"
        blob = READ(out / name, 8 << 20)
        NEED(blob == ENCODE(result[key]), "window report mismatch")
        files[name] = SHA(blob)
    for key in TAIL_PARTS:
        name = f"tail/{key}.json"
        files[name] = SHA(READ(out / name, 512 << 10))
    return files


def read_experiment(out, pin, exe_sha):
    raw = READ(out / "experimental.json", 16 << 20)
    NEED(SHA(raw) == pin, "window evidence digest")
    result = json.loads(raw)
    NEED(
        result["schema"] == "lf-native-joint-v1"
        and result["policy"] == POLICY
        and result["exe"] == exe_sha,
        "window evidence identity",
    )
    NEED(result["files"] == attachments(out, result), "incomplete or changed experimental attachments")
    return result


def record_experiment(out, result):
    result["files"] = attachments(out, result)
    raw = ENCODE(result)
    WRITE(out / "experimental.json", raw)
    seal = SHA(raw)
    NEED(read_experiment(out, seal, result["exe"]) == result, "window evidence after close")
    return seal


def candidate_file(exe):
    # Bind the same regular file for hashing and children launched from the checkout.
    path = exe.resolve(strict=True)
    NEED(path.is_file(), "expected regular executable: " + str(path))
    return path


def capture(exe, base, out):
    out = T["check_output"](base, out)
    exe = candidate_file(exe)
    out.mkdir()
    digest = SHA(exe.read_bytes())
    q = runpy.run_path(str(HERE / "check_quant_long.py"))
    result = {
        "schema": "lf-native-joint-v1",
        "exe": digest,
        "policy": POLICY,
        "controls": controls(exe),
    }
    for key, work in (
        ("fp32", lambda: measure_fp32(exe, base, q)),
        ("q8", lambda: measure_q8(exe, base, q)),
        ("y03", lambda: measure_y03(exe, base, q)),
        ("tail", lambda: measure_tail(exe, base, out)),
    ):
        result[key] = work()
        WRITE(out / (key + ".json"), ENCODE(result[key]))
        print(key, "complete", flush=True)
    NEED(SHA(exe.read_bytes()) == digest, "changed candidate")
    seal = record_experiment(out, result)
    print("WINDOW", seal)


def failed_cases(report, count, label):
    NEED(isinstance(report, dict), label + " report")
    passed, failed = report.get("passed"), report.get("failed")
    NEED(
        type(passed) is int and passed >= 0 and type(failed) is list and passed + len(failed) == count,
        label + " coverage",
    )
    return bool(failed)


def check_selectors(result):
    fp, q8, tail = (result[k] for k in ("selectors", "y11_long", "native_tail"))
    for label, reports in (("FP32", fp), ("Q8", q8["selectors"]), ("tail", tail["selectors"])):
        NEED(isinstance(reports, dict) and reports.keys() == set(MODES), label + " selector coverage")

    q8_failed = tail_failed = False
    for mode in MODES:
        fp_failed = failed_cases(fp[mode], 50, "FP32 " + mode)
        fp_exit = fp[mode].get("exit")
        NEED(type(fp_exit) is int and fp_exit == int(fp_failed), "FP32 exit " + mode)
        q8_failed |= failed_cases(q8["selectors"][mode], 261, "Q8 " + mode)

        entry = tail["selectors"][mode]
        NEED(
            isinstance(entry, dict)
            and type(entry.get("checks")) is int
            and entry["checks"] == 12
            and type(entry.get("errors")) is list
            and entry.get("status") == ("FAIL" if entry["errors"] else "PASS"),
            "tail result " + mode,
        )
        tail_failed |= bool(entry["errors"])

    NEED(type(q8.get("exit")) is int and q8["exit"] == int(q8_failed), "Q8 aggregate exit")
    NEED(tail.get("status") == ("FAIL" if tail_failed else "PASS"), "tail aggregate status")


def decision(result):
    NEED(
        result["t03"] is False
        and result["release"] is False
        and result["y07_subset"]["formal_t02"] is False,
        "invalid subset authority",
    )
    check_selectors(result)
    for mode in MODES:
        ref = result["references"].get(mode)
        NEED(isinstance(ref, dict), "Y03 reference " + mode)
        eligible = ref.get("eligible_for_y03")
        candidates = ("PASS", "FAIL") if eligible else ("BLOCKED",)
        NEED(
            type(eligible) is bool and ref.get("candidate") in candidates,
            "Y03 admission state " + mode,
        )

    cells = result["matrix"]
    NEED(isinstance(cells, dict) and cells.keys() == W["TARGETS"].keys(), "matrix coverage")
    NEED(all(isinstance(row, dict) for row in cells.values()), "matrix row")
    files = result["files"]
    failures, blocked = [], {}
    for key, target in W["TARGETS"].items():
        row = cells[key]
        # The suite has already audited the dependency graph. Keep its raw and effective states separate.
        raw = W["observed"](key, result)
        deps = row.get("blocked_by")
        NEED(
            row.get("target") == target
            and raw in ("PASS", "FAIL", "BLOCKED")
            and row.get("observed") == raw
            and type(deps) is list
            and row.get("status") == ("BLOCKED" if deps else raw),
            "matrix result " + key,
        )
        NEED(
            all(
                isinstance(dep, str) and dep != key and dep in cells
                and cells[dep].get("status") in ("FAIL", "BLOCKED")
                for dep in deps
            )
            and len(set(deps)) == len(deps),
            "matrix dependency " + key,
        )
        names = W["evidence"](key)
        present = [name for name in names if name in files]
        if raw == "BLOCKED":
            NEED(key.startswith("rust-y03-") and deps and not present, "unrun case evidence " + key)
            names = []
        NEED(row.get("evidence") == present == names, "matrix evidence " + key)
        if deps:
            blocked[key] = {"observed": raw, "blocked_by": deps}
        if raw == "FAIL":
            failures.append(key)

    for mode in MODES:
        upstream = f"y03-{mode}"
        expected_deps = [upstream] if cells[upstream]["status"] != "PASS" else []
        NEED(
            cells["rust-" + upstream]["blocked_by"] == expected_deps,
            "Y03 dependency " + mode,
        )

    NEED(result.get("status") == ("FAIL" if failures or blocked else "SUBSET_PASS"), "workstation status")
    # Retain the historical blocker IDs while still reporting actual observed failures and dependency blocks.
    aliases = {key: f"{mode}-y03" for mode in MODES for key in (f"y03-{mode}", f"rust-y03-{mode}")}
    order = ("native-y03", "stable-y03", "native", "stable", "y11-long", "native-tail")
    unmet = {aliases.get(k, k) for k in set(failures).union(blocked)}
    return {
        "blockers": ["formal-t02", *(k for k in order if k in unmet), *sorted(unmet.difference(order))],
        "failures": failures,
        "blocked": blocked,
        "formal_t02": False,
        "t03": False,
        "release": False,
        "exit": 1 if failures else 3,
    }


def joint(exe, base, out, job, pin, window_pin):
    exe = candidate_file(exe)
    candidate_sha = SHA(exe.read_bytes())
    experiment = read_experiment(out, window_pin, candidate_sha)
    suite = runpy.run_path(str(HERE.parent / "workstation_suite.py"))
    baseline = suite["audit"](exe, base, job, pin)
    verdict = decision(baseline)
    NEED(
        baseline["exe"] == candidate_sha == SHA(exe.read_bytes())
        and experiment == read_experiment(out, window_pin, candidate_sha),
        "evidence changed during audit",
    )
    verdict.update(
        suite=baseline["suite_id"],
        default=pin,
        experimental=window_pin,
        policy=POLICY,
        baseline={k: baseline[k] for k in ("selectors", "references", "y11_long", "native_tail")},
        fp32=experiment["fp32"]["summary"],
        q8={
            k: {"cases": len(v["rows"]), "failed": v["failed"]}
            for k, v in experiment["q8"]["reports"].items()
        },
        y03=experiment["y03"],
        tail=experiment["tail"],
    )
    print(ENCODE(verdict).decode())
    return verdict["exit"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("exe", "base", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument(
        "--joint", nargs=3, metavar=("WORKSTATION_JOB", "SUMMARY_SHA256", "EXPERIMENT_SHA256")
    )
    args = ap.parse_args()
    try:
        if args.joint:
            sys.exit(joint(args.exe, args.base, args.out, Path(args.joint[0]), *args.joint[1:]))
        capture(args.exe, args.base, args.out)
    except (
        OSError,
        ValueError,
        RuntimeError,
        LookupError,
        TypeError,
        subprocess.SubprocessError,
    ) as err:
        print("INCOMPLETE", err, file=sys.stderr)
        sys.exit(4)
