"""Full-vocabulary checks for isolated and chained Tiny CPU head execution."""

import argparse
import json
import os
import runpy
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
H = runpy.run_path(str(HERE / "head_ref.py"))
Q = runpy.run_path(str(HERE / "check_qsa.py"))
W, sha, V, N, STOPS = (H[k] for k in ("W", "sha", "VOCAB", "COUNT", "STOPS"))
MODES = ("isolated", "chain", "embedding", "previous")


def prepare(root, digest):
    if not root.is_absolute() or root.is_symlink() or root.resolve().is_relative_to(H["N"]["ROOT"]):
        raise ValueError("external reference required")
    read = Q["read_sealed"]
    meta = json.loads(read(root / "reference.json", digest, 256 << 10))
    art = meta.pop("artifacts")
    peak = meta.pop("maxima")
    ids = meta.pop("argmax")
    widths = {"x": 32, "hidden": 8, "logits": V, "embedding": V}
    if (
        meta != H["schema"]()
        or set(art) != {k + ".f32" for k in widths}
        or set(peak) != {"upstream_hidden", "upstream_logits", "fp64_hidden", "fp64_logits"}
    ):
        raise ValueError("bad head manifest")
    ref = {}
    for key, width in widths.items():
        name = key + ".f32"
        entry = art[name]
        size = N * width * 4
        data = read(root / name, entry["sha256"], size)
        if len(data) != size or entry["bytes"] != size:
            raise ValueError("bad reference length")
        ref[key] = np.frombuffer(data, "<f4").reshape(N, width)
        if not np.isfinite(ref[key]).all():
            raise ValueError("invalid reference values")
    mix, head, embedding = H["weights"]()
    if ids != ref["logits"].argmax(axis=1).tolist() or ids[-1] != 0:
        raise ValueError("wrong reference ids")
    if not np.array_equal(ref["hidden"], H["mixed"](ref["x"], mix, np.float32)):
        raise ValueError("wrong mixer reference")
    for key, weight in [("logits", head), ("embedding", embedding)]:
        if not np.array_equal(H["project"](weight, ref["hidden"]), ref[key]):
            raise ValueError("wrong head reference")
    return ref


def vector(v, size):
    if not isinstance(v, list) or len(v) != size or any(type(x) not in (float, int) for x in v):
        raise ValueError("bad vector")
    x = np.array(v, dtype="<f4")
    if not np.isfinite(x).all():
        raise ValueError("nonfinite vector")
    return x


def decode(data, receipt):
    if len(data) > 20 << 20 or data.count(b"LFHEAD1:") != N or data.count(b"LFHEADEND:") != 1:
        raise ValueError("missing or duplicate rows")
    body, end = data.split(b"LFHEADEND:")
    if json.loads(end.split(b"\n", 1)[0]) != receipt:
        raise ValueError("wrong receipt")
    rows = [
        json.loads(line.split(b"LFHEAD1:", 1)[1]) for line in body.splitlines() if b"LFHEAD1:" in line
    ]
    if len(rows) != N:
        raise ValueError("invalid row count")
    scores = []
    hidden = []
    summaries = []
    for i, row in enumerate(rows):
        text = row.pop("logits")
        h = row.pop("hidden")
        if row["row"] != i or not isinstance(text, str) or len(text) != 8 * V:
            raise ValueError("bad row or size")
        v = np.frombuffer(bytes.fromhex(text), "<f4")
        if v.shape != (V,) or not np.isfinite(v).all():
            raise ValueError("invalid logits")
        best = int(v.argmax())
        if (
            type(row["id"]) is not int
            or best != row["id"]
            or row["eos"] is not (best in STOPS)
            or vector([row["score"]], 1)[0] != v[best]
            or not np.array_equal(vector(row["stop_scores"], 2), v[STOPS])
        ):
            raise ValueError("wrong sampling record")
        scores.append(v)
        hidden.append(vector(h, 8))
        summaries.append(row)
    return np.stack(hidden), np.stack(scores), summaries


def compare(actual, ref):
    if any(v.shape != (V,) or not np.isfinite(v).all() for v in (actual, ref)):
        raise ValueError("invalid vocabulary")
    a = actual.astype("f8")
    b = ref.astype("f8")
    diff = abs(a - b)
    bad = np.flatnonzero(diff > 1e-5 + 1e-5 * abs(b))
    first = None
    if len(bad):
        i = int(bad[0])
        first = {"field": "logits", "id": i, "actual": float(a[i]), "expected": float(b[i])}
    elif a.argmax() != b.argmax():
        first = {"field": "argmax", "actual": int(a.argmax()), "expected": int(b.argmax())}
    return {
        "first": first,
        "max_abs": float(diff.max()),
        "errors": len(bad),
        "stop_max": float(diff[STOPS].max()),
    }


def packet(mode, ref):
    return {
        "mode": mode,
        "x": [] if mode == "isolated" else ref["x"].tolist(),
        "hidden": ref["hidden"].tolist() if mode == "isolated" else [],
    }


def capture(exe, mode, ref, workstation=False):
    target = "runtime::executor::diagnostics::head::y07_head_stream"
    blob = W["encode"](packet(mode, ref))
    p = subprocess.run(
        [str(exe), "lab", "y07", "head"]
        if workstation
        else [str(exe), "--ignored", "--exact", target, "--nocapture"],
        cwd=H["N"]["ROOT"],
        env={**os.environ, "LF_HEAD_STREAM": "1"},
        input=blob,
        stdout=subprocess.PIPE,
        timeout=90,
        check=True,
    )
    if workstation and (len(p.stdout.splitlines()) != N + 1 or not p.stdout.startswith(b"LFHEAD1:")):
        raise ValueError("invalid head stream")
    if not workstation and (target.encode() not in p.stdout or b"1 passed; 0 failed" not in p.stdout):
        raise ValueError("missing head test")
    receipt = {
        "model": Q["MODEL_ID"],
        "layout": Q["LAYOUT"],
        "input": W["digest"](blob),
        "mode": mode,
        "stops": STOPS,
    }
    return (*decode(p.stdout, receipt), receipt)


def analyze(mode, hidden, scores, ref):
    stats = []
    first = None
    for row in range(N):
        h = ref["hidden"][row]
        changed = np.flatnonzero(abs(hidden[row].astype("f8") - h) > 1e-5 + 1e-5 * abs(h.astype("f8")))
        detail = compare(scores[row], ref["logits"][row])
        stats.append(detail)
        if first is None and len(changed):
            first = {"row": row, "field": "hidden", "channel": int(changed[0])}
        if first is None and detail["first"]:
            first = {"row": row, **detail["first"]}
        if mode in ("embedding", "previous"):
            want = 2 if mode == "previous" and row == 3 else row
            expected = ref["embedding" if mode == "embedding" else "logits"][want]
            if (
                not np.allclose(hidden[row], ref["hidden"][want], rtol=1e-5, atol=1e-5)
                or compare(scores[row], expected)["first"]
            ):
                raise ValueError("wrong intervention")
    if mode in ("embedding", "previous") and (
        not first
        or (first["row"], first["field"])
        != {"embedding": (0, "logits"), "previous": (3, "hidden")}[mode]
    ):
        raise ValueError("wrong first difference")
    return {
        "first": first,
        "rows": stats,
        "max_abs": max(item["max_abs"] for item in stats),
        "stop_max": max(item["stop_max"] for item in stats),
    }


def run(root, digest, out, workstation=None):
    ref = prepare(root, digest)
    if out.resolve().is_relative_to(root.resolve()):
        raise ValueError("separate candidate required")
    writer = W["Writer"](out, "long")
    exe, identity = Q["build"]() if workstation is None else (workstation, sha(workstation))
    results = {}
    for mode in MODES:
        h, v, rows, receipt = capture(exe, mode, ref, workstation is not None)
        for key, x in [("hidden", h), ("logits", v)]:
            writer.publish(mode + "-" + key + ".f32", x.astype("<f4").tobytes(), N * V * 4)
        results[mode] = {"receipt": receipt, "predictions": rows, **analyze(mode, h, v, ref)}
    if sha(exe) != identity:
        raise ValueError("changed executable")
    prepare(root, digest)
    for name, item in writer.files.items():
        Q["read_sealed"](out / name, item["sha256"], item["bytes"])
    ok = all(results[k]["first"] is None for k in ("isolated", "chain"))
    report = {
        "status": "PASS" if ok else "FAIL",
        "schema": "head-cpu-v1",
        "reference": digest,
        ("workstation_exe" if workstation else "test_exe"): identity,
        "scripts": {k: sha(HERE / k) for k in ("check_head.py", "check_qsa.py", "qsa_ref.py")},
        "results": results,
        "artifacts": dict(writer.files),
    }
    writer.publish("report.json", W["encode"](report), 256 << 10, terminal=True)
    print(report["status"], N, N * V, sha(out / "report.json"))
    if not ok:
        raise SystemExit(str([v["first"] for v in results.values()]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workstation", type=Path)
    args = p.parse_args()
    run(args.reference, args.sha256, args.out, args.workstation)
