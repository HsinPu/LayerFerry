"""Compare independent Tiny GDN frames to isolated and chained Rust CPU stations."""

import argparse
import json
import os
import runpy
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
G = runpy.run_path(str(HERE / "gdn_ref.py"))
# Both helpers are generic: bounded read of an already sealed file, and Cargo artifact resolution.
Q = runpy.run_path(str(HERE / "check_qsa.py"))
ROOT, MODEL, N, FRAME, W, sha = (G[k] for k in ("ROOT", "MODEL", "N", "FRAME", "W", "sha"))
MODES = ("isolated", "chain", "split")


def compare(actual, ref):
    for rows in (actual, ref):
        if rows.dtype != FRAME or rows.shape != (N,):
            raise ValueError("wrong GDN frame count or shape")
        if not np.isfinite(np.ascontiguousarray(rows).view("<f4")).all():
            raise ValueError("nonfinite GDN frame")
    first = None
    first_row = N
    stats = {}
    for field in FRAME.names:
        got = actual[field].astype(np.float64)
        want = ref[field].astype(np.float64)
        delta = np.abs(got - want)
        denominator = np.abs(want)
        rel = np.divide(delta, denominator, out=np.zeros_like(delta), where=denominator != 0)
        bad = delta != 0 if field in ("x", "pair") else delta > 1e-5 + 1e-5 * denominator
        count = int(np.count_nonzero(bad))
        stats[field] = {"abs": float(delta.max()), "rel": float(rel.max()), "errors": count}
        if count:
            loc = np.unravel_index(int(bad.argmax()), bad.shape)
            row, *idx = map(int, loc)
            if row < first_row:
                first_row = row
                first = {
                    "row": row,
                    "field": field,
                    "index": idx,
                    "actual": float(got[loc]),
                    "expected": float(want[loc]),
                }
    return first, stats


def prepare(root, expected):
    if not root.is_absolute() or root.resolve().is_relative_to(ROOT) or root.is_symlink():
        raise ValueError("external reference directory required")
    read = Q["read_sealed"]
    m = json.loads(read(root / "reference.json", expected, 256 << 10))
    labels = {f"{kind}-{i}" for kind, i in G["CASES"]}
    names = {label + ".f32" for label in labels} | {f"upstream-{i}-hf.f32" for i in G["LAYERS"]}
    if (
        not isinstance(m, dict)
        or any(m.get(k) != v for k, v in G["schema"]().items())
        or set(m.get("cases", {})) != labels
        or set(m.get("artifacts", {})) != names
        or {f.name for f in root.iterdir()} != names | {"reference.json"}
    ):
        raise ValueError("wrong GDN manifest or files")
    g = runpy.run_path(str(HERE / "generate.py"))
    versions = {k: g[k].__version__ for k in ("torch", "transformers", "safetensors")} | {
        "numpy": np.__version__
    }
    if (
        m["files"] != g["EXPECTED"]
        or m["versions"] != versions
        or m["modeling"] != g["MODELING"]
        or sha(Path(g["hf"].__file__)) != m["modeling"]
        or any(sha(MODEL / k) != d for k, d in m["files"].items())
    ):
        raise ValueError("GDN model or environment changed")

    def fetch(name, size):
        entry = m["artifacts"][name]
        data = read(root / name, entry["sha256"], size)
        if len(data) != size or entry["bytes"] != size:
            raise ValueError("bad GDN artifact size")
        return data

    params = G["weights"]()
    cases = {}
    for kind, i in G["CASES"]:
        label = f"{kind}-{i}"
        data = fetch(label + ".f32", N * FRAME.itemsize)
        rows = np.frombuffer(data, FRAME)
        x = rows["x"].copy() if kind == "upstream" else G["formula"]()
        y = None
        if kind == "upstream":
            y = np.frombuffer(fetch(label + "-hf.f32", N * 8 * 4), "<f4").reshape(N, 8)
        meta, rebuilt = G["seal_case"](params[i], x, y)
        if rebuilt != data or meta != m["cases"][label]:
            raise ValueError(f"unreproducible reference {label}")
        cases[label] = rows
    return m, cases


def payload(rows, mode):
    # Never send Rust the current expected memory, tail, read, delta or final answer.
    if mode != "isolated":
        return rows["x"].tobytes()
    parts = []
    previous = np.zeros(1, dtype=FRAME)[0]
    for r in rows:
        parts.extend([r["x"], previous["tail"], previous["memory"]])
        parts.extend(r[k] for k in ("qkv", "features", "alpha", "b", "z", "rate"))
        for h in range(8):
            parts.extend(
                r[k][h] for k in ("decay", "beta", "q", "k", "v", "y", "norm", "gate", "gated")
            )
        previous = r
    return b"".join(x.tobytes() for x in parts)


def decode(buf, receipt):
    if buf.count(b"LFGDN1:") != 1 or buf.count(b"LFGEND:") != 1:
        raise ValueError("missing or repeated GDN capture")
    body = buf.split(b"LFGDN1:", 1)[1]
    n = N * FRAME.itemsize
    if not body[n:].startswith(b"\nLFGEND:"):
        raise ValueError("GDN payload length")
    got = json.loads(body[n + len(b"\nLFGEND:") :].split(b"\n", 1)[0])
    if got != receipt:
        raise ValueError("GDN receipt mismatch")
    return np.frombuffer(body[:n], FRAME)


def capture(exe, digest, layer, mode, rows, workstation=False):
    packet = payload(rows, mode)
    chunks = [3, 1, 4, 1, N - 9] if mode in ("split", "drop") else [N]
    expected = {
        "model": Q["MODEL_ID"],
        "layout": Q["LAYOUT"],
        "layer": layer,
        "mode": mode,
        "chunks": chunks,
        "input": W["digest"](packet),
        "rows": N,
    }
    name = "runtime::executor::diagnostics::gdn::y07_gdn_station_stream"
    proc = subprocess.run(
        [str(exe), "lab", "y07", "gdn"]
        if workstation
        else [str(exe), "--ignored", "--exact", name, "--nocapture"],
        cwd=ROOT,
        env={**os.environ, "LF_GDN_LAYER": str(layer), "LF_GDN_MODE": mode},
        input=bytes([layer, (*MODES, "reverse", "drop").index(mode)]) + packet
        if workstation
        else packet,
        stdout=subprocess.PIPE,
        check=True,
        timeout=120,
    )
    if workstation and (not proc.stdout.startswith(b"LFGDN1:") or not proc.stdout.endswith(b"}\n")):
        raise ValueError("GDN frame boundaries")
    if len(proc.stdout) > (4 << 20) or sha(exe) != digest:
        raise ValueError("bad GDN executable or capture size")
    return decode(proc.stdout, expected), expected


def check_isolation(baseline, changed):
    # Three unrelated injected operands at t=3 must affect only their immediate consumers.
    for field in FRAME.names:
        changed_rows = np.any(
            baseline[field] != changed[field], axis=tuple(range(1, baseline[field].ndim))
        )
        rows = [3] if field in ("features", "tail", "gated", "output") else []
        if np.flatnonzero(changed_rows).tolist() != rows:
            raise ValueError(f"isolation leak or ignored operand: {field}")


def fault(mode, first):
    expected = {"reverse": 0, "drop": 3}[mode]
    if not first or first["field"] != "features" or first["row"] != expected:
        raise ValueError(f"wrong first difference: {mode} {first}")


def run(root, expected, out, workstation=None):
    script = sha(Path(__file__))
    helper = sha(HERE / "check_qsa.py")
    info, cases = prepare(root, expected)
    if out.resolve().is_relative_to(root.resolve()):
        raise ValueError("candidate inside reference")
    writer = W["Writer"](out, "long")
    exe, digest = Q["build"]() if workstation is None else (workstation, sha(workstation))
    entries = []
    controls = []
    first = None
    limit = FRAME.itemsize * N
    for kind, layer in G["CASES"]:
        name = f"{kind}-{layer}"
        ref = cases[name]
        outputs = {}
        for mode in MODES:
            rows, receipt = capture(exe, digest, layer, mode, ref, workstation is not None)
            writer.publish(f"{name}-{mode}.f32", rows.tobytes(), limit)
            diff, stats = compare(rows, ref)
            if first is None and diff:
                first = {"case": name, "mode": mode, **diff}
            entries.append(
                {
                    "case": name,
                    "receipt": receipt,
                    "first": diff,
                    "stats": stats,
                    "underflows": int(np.count_nonzero(rows["decay"] == 0)),
                }
            )
            outputs[mode] = rows
        if outputs["chain"].tobytes() != outputs["split"].tobytes() and first is None:
            # Strict same-build check: even a single signed-zero change is observable.
            i = next(
                i for i in range(N) if outputs["chain"][i].tobytes() != outputs["split"][i].tobytes()
            )
            field = next(
                k
                for k in FRAME.names
                if outputs["chain"][k][i].tobytes() != outputs["split"][k][i].tobytes()
            )
            first = {"case": name, "mode": "split", "row": i, "field": field, "reason": "not bit-exact"}
        if first:
            break
        if kind == "formula":
            for mode in ("reverse", "drop"):
                bad, receipt = capture(exe, digest, layer, mode, ref, workstation is not None)
                diff, _ = compare(bad, ref)
                fault(mode, diff)
                writer.publish(f"{name}-{mode}.f32", bad.tobytes(), limit)
                controls.append({"case": name, "receipt": receipt, "first": diff})
            operands = ref.copy()
            for key in ("qkv", "norm", "gated"):
                operands[key][3] += 1
            changed, receipt = capture(
                exe, digest, layer, "isolated", operands, workstation is not None
            )
            check_isolation(outputs["isolated"], changed)
            writer.publish(f"{name}-intervention.f32", changed.tobytes(), limit)
            controls.append({"case": name, "receipt": receipt, "intervene_at": 3})
    if (
        sha(exe) != digest
        or sha(root / "reference.json") != expected
        or G["sources"]() != info["sources"]
        or sha(Path(__file__)) != script
        or sha(HERE / "check_qsa.py") != helper
    ):
        raise ValueError("changed GDN inputs or runner")
    for directory, artifacts in ((root, info["artifacts"]), (writer.out, writer.files)):
        for name, entry in artifacts.items():
            Q["read_sealed"](directory / name, entry["sha256"], entry["bytes"])
    if first is None and (
        len(entries) != len(cases) * len(MODES) or len(controls) != 3 * len(G["LAYERS"])
    ):
        raise ValueError("incomplete GDN run")
    report = {
        "schema": "gdn-cpu-v1",
        "status": "FAIL" if first else "PASS",
        "first": first,
        "reference": expected,
        "checker": script,
        "helper": helper,
        ("workstation_exe" if workstation else "test_exe"): digest,
        "cases": entries,
        "controls": controls,
        "artifacts": dict(writer.files),
        "data_bytes": writer.used,
    }
    writer.publish("report.json", W["encode"](report), 256 << 10, terminal=True)
    print(report["status"], len(entries), len(controls), sha(writer.out / "report.json"))
    if first:
        raise SystemExit(str(first))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--sha256", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workstation", type=Path)
    args = ap.parse_args()
    run(args.reference, args.sha256, args.out, args.workstation)
