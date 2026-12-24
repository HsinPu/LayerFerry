"""Y07 HC: frozen operands, internal stage chaining and isolation controls."""

import argparse
import json
import os
import runpy
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
H = runpy.run_path(str(HERE / "hc_ref.py"))
Q = runpy.run_path(str(HERE / "check_qsa.py"))
W, sha = H["W"], H["sha"]
WIDTH = {
    "norm": 32,
    "down": 4,
    "latent": 4,
    "up": 32,
    "coeff": 32,
    "mixed": 8,
    "inject": 4,
    "gate": 4,
    "residual": 32,
}


def delta(actual, expected):
    if (
        not isinstance(actual, list)
        or len(actual) != len(expected)
        or not all(type(x) in (float, int) for x in actual)
    ):
        raise ValueError("bad HC shape or scalar")
    a, b = np.array(actual, dtype="<f4").astype("f8"), np.array(expected, dtype="<f4").astype("f8")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("nonfinite HC")
    d = abs(a - b)
    bad = np.flatnonzero(d > 1e-5 + 1e-5 * abs(b))
    return (int(bad[0]) if bad.size else None), float(d.max())


def sample(row, isolated):
    operands = {k: row[k] for k in ("site", "row", "x", "y")}
    operands["frozen"] = (
        {k: v for k, v in row["fields"].items() if k not in ("mixed", "residual")} if isolated else None
    )
    return operands


def decode(data, receipt):
    if len(data) > 2 << 20 or data.count(b"LFHC1:") != 1:
        raise ValueError("missing or duplicate capture")
    result = json.loads(data.split(b"LFHC1:")[1].split(b"\n", 1)[0])
    if result.get("receipt") != receipt:
        raise ValueError("bad HC receipt")
    return result


def prepare(root, digest):
    if not root.is_absolute() or root.is_symlink() or root.resolve().is_relative_to(H["N"]["ROOT"]):
        raise ValueError("external reference required")
    read = Q["read_sealed"]
    meta = json.loads(read(root / "reference.json", digest, 256 << 10))
    info = meta.pop("artifacts")
    maxima = meta.pop("maxima")
    if meta != H["schema"]() or set(info) != {"cases.json"} or set(maxima) != {"fp64", "upstream"}:
        raise ValueError("invalid reference")
    data = read(root / "cases.json", info["cases.json"]["sha256"], 2 << 20)
    rows = json.loads(data)
    if len(data) != info["cases.json"]["bytes"] or len(rows) != 17 * 9:
        raise ValueError("incomplete HC cases")
    for i, r in enumerate(rows):
        site, pos = divmod(i, 9)
        keys = list(WIDTH) if site < 16 else list(WIDTH)[:6]
        if (r["site"], r["row"]) != (site, pos) or set(r["fields"]) != set(keys):
            raise ValueError("wrong HC site")
        delta(r["x"], [0] * 32)
        if site < 16:
            delta(r["y"], [0] * 8)
        elif r["y"] is not None:
            raise ValueError("unexpected output injection")
        for k in keys:
            delta(r["fields"][k], [0] * WIDTH[k])
    return rows


def capture(exe, packet, workstation=False):
    target = "runtime::executor::diagnostics::ple_hc::y07_hc_stream"
    blob = W["encode"](packet)
    p = subprocess.run(
        [str(exe), "lab", "y07", "hc"]
        if workstation
        else [str(exe), "--ignored", "--exact", target, "--nocapture"],
        cwd=H["N"]["ROOT"],
        input=blob,
        env={**os.environ, "LF_HC_STREAM": "1"},
        stdout=subprocess.PIPE,
        timeout=90,
        check=True,
    )
    if workstation and (not p.stdout.startswith(b"LFHC1:") or len(p.stdout.splitlines()) != 1):
        raise ValueError("bad HC frame")
    if not workstation and (target.encode() not in p.stdout or b"1 passed; 0 failed" not in p.stdout):
        raise ValueError("missing named HC test")
    return decode(p.stdout, {"model": Q["MODEL_ID"], "layout": Q["LAYOUT"], "input": W["digest"](blob)})


def compare(cases, expected):
    first = None
    maxima = {}
    count = 0
    if len(cases) != len(expected):
        raise ValueError("wrong number of HC outputs")
    for i in sorted(range(len(cases)), key=lambda i: (i % 9, i // 9)):
        got, ref = cases[i], expected[i]
        fields = got["fields"]
        if (got["site"], got["row"]) != (ref["site"], ref["row"]) or set(fields) != set(ref["fields"]):
            raise ValueError("inconsistent HC output")
        for key in WIDTH:
            if key not in fields:
                continue
            col, peak = delta(fields[key], ref["fields"][key])
            count += len(fields[key])
            maxima[key] = max(maxima.get(key, 0.0), peak)
            if first is None and col is not None:
                first = {
                    "site": H["SITES"][ref["site"]],
                    "row": ref["row"],
                    "field": key,
                    "column": col,
                    "actual": fields[key][col],
                    "expected": ref["fields"][key][col],
                }
    return {"first": first, "max_abs": maxima, "elements": count, "cases": len(cases)}


def run(root, digest, out, workstation=None):
    rows = prepare(root, digest)
    if out.resolve().is_relative_to(root.resolve()):
        raise ValueError("separate candidate required")
    writer = W["Writer"](out, "short")
    exe, identity = Q["build"]() if workstation is None else (workstation, sha(workstation))
    stats = {}
    base = None
    controls = []
    for mode in ("isolated", "chain", "intervention"):
        packet = [sample(r, mode != "chain") for r in rows]
        if mode == "intervention":
            # Alter one frozen operand per site. No other row or downstream station may move.
            for i in range(17):
                f = packet[9 * i + 8]["frozen"]
                if i < 16:
                    f["gate"] = [0.0] * 4
                else:
                    f["coeff"] = [0.0] * 32
        result = capture(exe, packet, workstation is not None)
        writer.publish(mode + ".json", W["encode"](result), 2 << 20)
        cases = result["cases"]
        summary = compare(cases, rows)
        if mode == "isolated":
            base = cases
        if mode != "intervention":
            stats[mode] = summary
            continue
        if base is None:
            raise ValueError("missing isolation baseline")
        for j, (before, after) in enumerate(zip(base, cases, strict=True)):
            site, pos = divmod(j, 9)
            key = "mixed" if site == 16 else "residual"
            changed = {k for k, v in before["fields"].items() if v != after["fields"][k]}
            if changed != ({key} if pos == 8 else set()):
                raise ValueError("HC isolation leak")
            if pos == 8:
                actual = after["fields"][key]
                expected = rows[j]["x"] if site < 16 else [0.0] * 8
                col, _ = delta(actual, rows[j]["fields"][key])
                if col is None or delta(actual, expected)[1] != 0:
                    raise ValueError("invalid HC control")
                controls.append({"site": site, "row": pos, "field": key, "column": col})
    if identity != sha(exe) or prepare(root, digest) != rows:
        raise ValueError("changed HC evidence")
    for name, item in writer.files.items():
        Q["read_sealed"](out / name, item["sha256"], item["bytes"])
    passed = all(v["first"] is None for v in stats.values()) and len(controls) == 17
    report = {
        "schema": "hc-cpu-v1",
        "reference": digest,
        ("workstation_exe" if workstation else "test_exe"): identity,
        "scripts": {p: sha(HERE / p) for p in ("check_hc.py", "check_qsa.py", "qsa_ref.py")},
        "stats": stats,
        "controls": controls,
        "artifacts": dict(writer.files),
        "status": "PASS" if passed else "FAIL",
    }
    writer.publish("report.json", W["encode"](report), 256 << 10, terminal=True)
    print(report["status"], len(rows), len(controls), sha(out / "report.json"))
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
