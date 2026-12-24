"""Y07 CPU FP32 routed and shared experts. No changes to the CLI or Y11 oracle."""

import argparse
import json
import os
import runpy
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
H = runpy.run_path(str(HERE / "moe_ref.py"))
Q = runpy.run_path(str(HERE / "check_qsa.py"))
W, sha, SHAPES = H["W"], H["sha"], H["SHAPES"]


def array(key, v):
    a = np.asarray(v)
    if a.shape != SHAPES[key] or a.dtype.kind not in "ifu" or not np.isfinite(a).all():
        raise ValueError(f"bad {key}")
    if key == "top":
        if any(type(i) is not int or not 0 <= i < 32 for i in v) or len(set(v)) != 9:
            raise ValueError("bad top")
        return a
    if np.max(np.abs(a)) > float(np.finfo(np.float32).max):
        raise ValueError("bad magnitude")
    return a.astype(np.float32).astype(np.float64)


def sample(item, isolated):
    packet = {k: item[k] for k in ("layer", "row", "x")}
    packet["frozen"] = (
        {k: v for k, v in item["fields"].items() if k not in ("output", "den")} if isolated else None
    )
    return packet


def prepare(root, digest):
    if not root.is_absolute() or root.is_symlink() or root.resolve().is_relative_to(H["N"]["ROOT"]):
        raise ValueError("external reference required")
    read = Q["read_sealed"]
    meta = json.loads(read(root / "reference.json", digest, 256 << 10))
    art = meta.pop("artifacts")
    peak = meta.pop("maxima")
    if meta != H["schema"]() or set(art) != {"cases.json"} or set(peak) != {"fp64", "upstream"}:
        raise ValueError("invalid reference")
    blob = read(root / "cases.json", art["cases.json"]["sha256"], 8 << 20)
    rows = json.loads(blob)
    if len(rows) != 64 or len(blob) != art["cases.json"]["bytes"]:
        raise ValueError("missing rows")
    for j, r in enumerate(rows):
        if (r["row"], r["layer"]) != divmod(j, 8) or set(r["fields"]) != set(SHAPES):
            raise ValueError("invalid row")
        array("output", r["x"])
        for k, v in r["fields"].items():
            array(k, v)
    return rows


def decode(data, receipt):
    if len(data) > 8 << 20 or data.count(b"LFMOE1:") != 1:
        raise ValueError("missing or duplicate capture")
    result = json.loads(data.split(b"LFMOE1:")[1].split(b"\n", 1)[0])
    if result.get("receipt") != receipt:
        raise ValueError("bad MoE receipt")
    return result


def capture(exe, packet, workstation=False):
    target = "runtime::executor::diagnostics::moe::y07_moe_stream"
    blob = W["encode"](packet)
    p = subprocess.run(
        [str(exe), "lab", "y07", "moe"]
        if workstation
        else [str(exe), "--ignored", "--exact", target, "--nocapture"],
        cwd=H["N"]["ROOT"],
        input=blob,
        env={**os.environ, "LF_MOE_STREAM": "1"},
        stdout=subprocess.PIPE,
        timeout=90,
        check=True,
    )
    if workstation and (not p.stdout.startswith(b"LFMOE1:") or len(p.stdout.splitlines()) != 1):
        raise ValueError("bad moe frame")
    if not workstation and (target.encode() not in p.stdout or b"1 passed; 0 failed" not in p.stdout):
        raise ValueError("missing named MoE test")
    return decode(p.stdout, {"model": Q["MODEL_ID"], "layout": Q["LAYOUT"], "input": W["digest"](blob)})


def compare(cases, rows):
    maxima = {}
    first = None
    count = 0
    for case, ref in zip(cases, rows, strict=True):
        row, layer = ref["row"], ref["layer"]
        fields = case["fields"]
        if (case["row"], case["layer"]) != (row, layer) or set(fields) != set(SHAPES):
            raise ValueError("wrong MoE capture")
        for k in SHAPES:
            a = array(k, fields[k])
            b = array(k, ref["fields"][k])
            delta = abs(a - b)
            count += a.size
            maxima[k] = max(maxima.get(k, 0.0), float(delta.max()))
            bad = np.argwhere(delta > (0.0 if k == "top" else 1e-5 + 1e-5 * abs(b)))
            if len(bad) and first is None:
                index = tuple(bad[0])
                first = {
                    "row": row,
                    "layer": layer,
                    "field": k,
                    "index": list(map(int, index)),
                    "actual": a[index].item(),
                    "expected": b[index].item(),
                }
            if (
                k in ("prob", "weights")
                and (np.any(a < 0) or abs(float(a.sum()) - 1.0) > 1e-5)
                and first is None
            ):
                first = {"row": row, "layer": layer, "field": k, "reason": "invalid probability vector"}
            if k == "den" and a[0] <= 0:
                raise ValueError("invalid selected denominator")
    return {"first": first, "max_abs": maxima, "elements": int(count), "cases": len(rows)}


def controls(cases, refs):
    # Counterexamples for the comparator, never used to populate the independent oracle.
    found = []
    for case, ref in zip(cases, refs, strict=True):
        if case["row"] != 4:
            continue
        v = case["fields"]
        double = (array("output", v["output"]) + array("shared", v["shared"])).tolist()
        for label, key, changes in [
            ("skip_den", "weights", {"weights": v["mass"]}),
            ("swap", "gate", {"gate": v["up"], "up": v["gate"]}),
            ("twice", "output", {"output": double}),
        ]:
            diff = compare([{**case, "fields": {**v, **changes}}], [ref])["first"]
            if not diff or diff["field"] != key:
                raise ValueError(f"wrong first difference {label} at {case['layer']}")
            found.append({"fault": label, **diff})
    return found


def run(root, digest, out, workstation=None):
    rows = prepare(root, digest)
    if out.resolve().is_relative_to(root.resolve()):
        raise ValueError("separate candidate required")
    writer = W["Writer"](out, "long")
    exe, identity = Q["build"]() if workstation is None else (workstation, sha(workstation))
    stats = {}
    faults = []
    for mode in ("isolated", "chain", "intervention"):
        packet = [sample(r, mode != "chain") for r in rows]
        if mode == "intervention":
            for item in packet:
                if item["row"] == 5:
                    item["frozen"]["scale"] = [0.0]
        result = capture(exe, packet, workstation is not None)
        writer.publish(mode + ".json", W["encode"](result), 8 << 20)
        cases = result["cases"]
        summary = compare(cases, rows)
        if mode == "isolated":
            baseline = cases
        if mode != "intervention":
            stats[mode] = summary
            if mode == "chain" and summary["first"] is None:
                faults = controls(cases, rows)
        else:
            for before, after in zip(baseline, cases, strict=True):
                changed = {k for k in SHAPES if before["fields"][k] != after["fields"][k]}
                if before["row"] == 5:
                    if changed != {"shared"} or any(after["fields"]["shared"]):
                        raise ValueError("frozen injection failed")
                elif changed:
                    raise ValueError("leak between MoE rows")
    if sha(exe) != identity or prepare(root, digest) != rows:
        raise ValueError("changed evidence")
    for name, item in writer.files.items():
        Q["read_sealed"](out / name, item["sha256"], item["bytes"])
    passed = all(v["first"] is None for v in stats.values()) and len(faults) == 24
    report = {
        "status": "PASS" if passed else "FAIL",
        "schema": "moe-stages-v1",
        ("workstation_exe" if workstation else "test_exe"): identity,
        "reference": digest,
        "stats": stats,
        "faults": faults,
        "scripts": {p: sha(HERE / p) for p in ("check_moe_stages.py", "check_qsa.py", "qsa_ref.py")},
        "artifacts": dict(writer.files),
    }
    writer.publish("report.json", W["encode"](report), 256 << 10, terminal=True)
    print(report["status"], len(rows), len(faults), sha(out / "report.json"))
    if not passed:
        raise SystemExit(str(stats))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workstation", type=Path)
    args = p.parse_args()
    run(args.reference, args.sha256, args.out, args.workstation)
