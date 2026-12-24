"""Y07 operator checker. Frozen operands and isolated attention replay; no CLI changes."""

import argparse
import hashlib
import io
import json
import os
import runpy
import subprocess
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R = runpy.run_path(str(HERE / "qsa_ref.py"))
N, POINTS, CASES, W, sha = (R[k] for k in ("N", "POINTS", "CASES", "W", "sha"))

PAIRS = {"q": "q_norm", "k": "norm_k", "index_q": "index_norm", "block": "block_norm"}


def compare(actual, ref, stats, isolated=False):
    if actual.keys() != ref.keys():
        raise ValueError("station coverage")
    first = None
    for key, y in ref.items():
        x = actual[key]
        if (
            x.shape != y.shape
            or x.dtype != y.dtype
            or not np.isfinite(x).all()
            or not np.isfinite(y).all()
        ):
            raise ValueError(f"{key}: shape, dtype or nonfinite")
        delta = np.abs(x.astype("f8") - y.astype("f8"))
        denom = np.abs(y.astype("f8"))
        relative = np.divide(delta, denom, where=denom != 0, out=np.zeros_like(delta))
        bad = (x != y) if y.dtype.kind == "i" or key == "input" else delta > 1e-5 + 1e-5 * denom
        if key in PAIRS:
            before = (ref if isolated else actual)[PAIRS[key]]
            bad[:, 16:] |= x[:, 16:].view("<u4") != before[:, 16:].view("<u4")
        s = stats.setdefault(
            key, {"checks": 0, "values": 0, "errors": 0, "max_abs": 0.0, "max_rel_nonzero": 0.0}
        )
        s["checks"] += 1
        s["values"] += x.size
        s["errors"] += int(bad.sum())
        s["max_abs"] = max(s["max_abs"], float(delta.max(initial=0)))
        s["max_rel_nonzero"] = max(s["max_rel_nonzero"], float(relative.max(initial=0)))
        if bad.any() and first is None:
            j = tuple(np.argwhere(bad)[0])
            first = {
                "field": key,
                "coordinate": [int(k) for k in j],
                "actual": x[j].item(),
                "expected": y[j].item(),
            }
    return first


def mask_digest(ref):
    h = hashlib.sha256()
    for n in range(1, N + 1):
        if n < 2052:
            h.update(bytes([1]) * n)
            continue
        rows = ref[n]["rows"]
        if len(rows) != 2048 + n % 4 or rows[0] < 0 or rows[-1] >= n or np.any(np.diff(rows) <= 0):
            raise ValueError("invalid reference mask")
        mask = np.zeros(n, np.uint8)
        mask[rows] = 1
        h.update(mask.tobytes())
    return h.hexdigest()


def decode(frame, layer, n, ref):
    if (
        set(frame) != {"layer", "n", "rows", "detail"}
        or frame["layer"] != layer
        or frame["n"] != n
        or set(frame["detail"]) != set(ref) - {"rows"}
    ):
        raise ValueError("bad station receipt")
    fields = {**frame["detail"], "rows": frame["rows"]}
    result = {}
    for k, target in ref.items():
        data = fields[k]
        allowed = (int,) if target.dtype.kind == "i" else (float, int)
        if (
            not isinstance(data, list)
            or len(data) != target.size
            or any(type(v) not in allowed for v in data)
        ):
            raise ValueError(f"bad {k} payload")
        result[k] = np.asarray(data, dtype=target.dtype).reshape(target.shape)
    return result


def cutoff(scores):
    if len(scores) <= 512:
        return None
    order = np.argsort(-scores, kind="stable")
    last, other = map(int, order[511:513])
    return {
        "last": last,
        "next": other,
        "gap": float(scores[last]) - float(scores[other]),
        "ties": int((scores == scores[last]).sum()),
    }


def faults(samples):
    # Negative controls on copies of reference stations; never mutate a candidate or publish as input.
    found = {}

    def check(label, n, k, bad, baseline=None):
        ref = samples[n] if baseline is None else baseline
        first = compare(dict(ref, **{k: bad}), ref, {})
        if first is None or first["field"] != k:
            raise ValueError(f"missed control {label}")
        found[label] = {"n": n, **first}

    z = samples[4]["index_norm"][None]
    axes = R["rotate"](z, [[1, 2, 3]])[0]
    check("axis_swap", 4, "index_q", R["rotate"](z, [[1, 3, 2]])[0], dict(samples[4], index_q=axes))
    check("position_reset", 257, "q", samples[257]["q_norm"])
    check("group_end", 8, "block", R["rotate"](samples[8]["block_norm"], [[7, 7, 7]]))
    original = samples[8]["block_norm"]
    phase = np.float32(4) / (10_000_000.0 ** (np.arange(8) / 8)).astype("f4")
    a, b = original[:, :8], original[:, 8:16]
    wrong = original.copy()
    wrong[:, :8] = a * np.sin(phase) - b * np.cos(phase)
    wrong[:, 8:16] = b * np.sin(phase) + a * np.cos(phase)
    check("cos_sin_swap", 8, "block", wrong)
    check("tail_rotation", 2053, "tail", R["rotate"](samples[2053]["tail"], [[2052] * 3]))
    check("tail_repeated", 7, "positions", np.array([4, 5, 5], dtype="<i8"))
    future = samples[2052]["rows"].copy()
    future[-1] = 2052
    check("future", 2052, "rows", future)
    check("gate_half", 9, "gate", samples[9]["raw_qg"].ravel()[1024:].reshape(16, 64))
    check("kv_head", 1, "attended", np.roll(samples[1]["attended"], 8, axis=0))
    check("zero_attention", 5, "prob", np.zeros_like(samples[5]["prob"]))
    return found


HISTORY = ("keys", "values", "raw", "groups")
OPERANDS = (
    "input",
    "raw_k",
    "norm_k",
    "raw_index",
    "index_norm",
    "index_q",
    "mean",
    "block_norm",
    "scores",
    "raw_qg",
    "q_norm",
    "q",
    "gate",
    "attended",
    "gated",
    "rows",
)
ROOT = HERE.parents[1]
MODEL_ID = "74bfd7f35cdb65070ed6c61a334c56d3e4fc4e198c0ef1f3f853234771e39805"
LAYOUT = "187b93f87f0f385e50ce3fb097314923b8d9cc6f6219a1cce80c0b8c1fa0f0f9"


def injections(history, ref):
    # Exact LE words. Row indices <=2052 are exactly representable as FP32.
    data = [history[k] for k in HISTORY]
    data.extend(ref[n][k] for n in POINTS for k in OPERANDS)
    return b"".join(a.astype("<f4", copy=False).tobytes() for a in data)


def validate_manifest(m):
    labels = [f"{kind}-{layer}" for kind, layer in CASES]
    if (
        m.get("schema") != "tiny-y07-qsa-v2"
        or m.get("selector") != "stable-index-v1"
        or m.get("threads") != 1
        or m.get("sources") != R["sources"]()
        or m.get("ids") != [(17 * i + 42) % 8192 for i in range(N)]
        or [c["case"] for c in m["cases"]] != labels
        or set(m["artifacts"]) != {s + ".npz" for s in labels}
        or m.get("numpy") != np.__version__
    ):
        raise ValueError("invalid Y07 sources or schedule")
    g = runpy.run_path(str(HERE / "generate.py"))
    if (
        m["files"] != g["EXPECTED"]
        or m["modeling"] != g["MODELING"]
        or sha(Path(g["hf"].__file__)) != m["modeling"]
        or any(sha(R["MODEL"] / k) != v for k, v in m["files"].items())
    ):
        raise ValueError("changed model or upstream")
    for case in m["cases"]:
        if (
            case["points"] != list(POINTS)
            or case["fp64_checks"] != 80
            or (case["case"].startswith("upstream") and case["masks"] != N)
        ):
            raise ValueError("incomplete station oracle")
    expected = [
        (n, last, drop, [2052] if n == 2053 else [])
        for last, drop in ((1.0, 512), (float(np.nextafter(np.float32(1), np.float32(2))), 511))
        for n in (2052, 2053)
    ]
    if [(r["n"], r["last"], r["omitted"], r["tail"]) for r in m["controls"]] != expected:
        raise ValueError("cutoff checks")


def unpack(data, kind, layer):
    if len(data) > 8 << 20 or not zipfile.is_zipfile(io.BytesIO(data)):
        raise ValueError("invalid archive")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        if sum(p.file_size for p in archive.infolist()) > 8 << 20:
            raise ValueError("archive budget")
    with np.load(io.BytesIO(data), allow_pickle=False) as a:
        if len(a.files) != len(set(a.files)):
            raise ValueError("duplicate field")
        arrays = dict(a.items())
    x = arrays.pop("inputs")
    if kind == "formula" and not np.array_equal(x, R["formula"](N)):
        raise ValueError("changed formula input")
    # Regenerate every independent field from the sealed inputs BEFORE starting Rust.
    expected_history = {}
    ref = R["stations"](R["S"]["weights"]()[layer], x, history=expected_history)
    if kind == "upstream":
        hf = arrays.pop("upstream_output")
        indices = arrays.pop("upstream_selected")
        if hf.shape != (N, 8) or indices.shape != (2, 2051):
            raise ValueError("upstream shapes")
        for n, row in ref.items():
            R["agreement"](row["output"], hf[n - 1], f"HF {layer} {n}")
        for n, row in enumerate(indices, 2052):
            if np.any(row < -1) or not np.array_equal(np.sort(row[row >= 0]), ref[n]["rows"]):
                raise ValueError("HF cutoff")

    def verified(k, want):
        a = arrays.pop(k)
        if (
            a.dtype != want.dtype
            or a.shape != want.shape
            or a.tobytes() != want.tobytes()
            or not np.isfinite(a).all()
        ):
            raise ValueError(f"oracle drift: {k}")
        return a

    history = {k: verified(k, v) for k, v in expected_history.items()}
    frozen = {n: {k: verified(f"{n}_{k}", v) for k, v in row.items()} for n, row in ref.items()}
    if arrays:
        raise ValueError("unexpected oracle fields")
    return x, history, frozen


def read_sealed(path, expected, limit):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError("invalid sealed path")
    with path.open("rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit or W["digest"](data) != expected:
        raise ValueError("reference digest")
    return data


def prepare(root, expected):
    if not root.is_absolute() or root.resolve().is_relative_to(ROOT) or root.is_symlink():
        raise ValueError("external sealed reference required")
    m = json.loads(read_sealed(root / "reference.json", expected, 256 << 10))
    validate_manifest(m)
    cases = {}
    for kind, layer in CASES:
        key = f"{kind}-{layer}"
        name = key + ".npz"
        entry = m["artifacts"][name]
        data = read_sealed(root / name, entry["sha256"], 8 << 20)
        if len(data) != entry["bytes"]:
            raise ValueError("reference byte count")
        cases[key] = unpack(data, kind, layer)
    return m, cases


def build():
    cmd = [
        "cargo",
        "test",
        "--release",
        "--no-default-features",
        "--frozen",
        "--lib",
        "--no-run",
        "--message-format=json",
    ]
    result = subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.PIPE, timeout=180)
    artifacts = [json.loads(a) for a in result.stdout.splitlines()]
    (exe,) = [Path(a["executable"]) for a in artifacts if a.get("executable") and a["profile"]["test"]]
    return exe, sha(exe)


def capture(exe, digest, layer, mode, payload, workstation=False):
    name = "runtime::executor::diagnostics::qsa::y07_stations"
    env = dict(os.environ, LF_Y07_LAYER=str(layer), LF_Y07_MODE=mode)
    run = subprocess.run(
        [str(exe), "lab", "y07", "qsa"]
        if workstation
        else [str(exe), "--ignored", "--exact", name, "--nocapture"],
        input=bytes([layer, int(mode == "isolated")]) + payload if workstation else payload,
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        check=True,
        timeout=180,
    )
    if sha(exe) != digest or len(run.stdout) > 24 << 20:
        raise ValueError("test exe changed or output over budget")
    frames = []
    end = None
    for line in run.stdout.splitlines():
        if workstation and not line.startswith((b"LFQEND:", b"LFQSA:")):
            raise ValueError("unexpected QSA frame")
        if b"LFQSA:" in line:
            if end is not None:
                raise ValueError("frame after final receipt")
            frames.append(json.loads(line.split(b"LFQSA:", 1)[1]))
        if b"LFQEND:" in line:
            if end is not None:
                raise ValueError("duplicate final receipt")
            end = json.loads(line.split(b"LFQEND:", 1)[1])
    if end is None or len(frames) != len(POINTS):
        raise ValueError("incomplete Rust station trace")
    identity = {
        "model": MODEL_ID,
        "layout": LAYOUT,
        "layer": layer,
        "input": W["digest"](payload),
        "mode": mode,
        "processed": N if mode == "chain" else len(POINTS),
    }
    if {k: v for k, v in end.items() if k != "mask"} != identity:
        raise ValueError("unexpected test identity or injection receipt")
    return frames, end


def run(root, expected, out, workstation=None):
    m, cases = prepare(root, expected)
    script = sha(Path(__file__))
    writer = W["Writer"](out, "long")
    exe, digest = build() if workstation is None else (workstation, sha(workstation))
    summary: list[dict] = []
    first = None
    for kind, layer in CASES:
        label = f"{kind}-{layer}"
        x, h, ref = cases[label]
        checks = faults(ref)
        wanted = mask_digest(ref)
        for mode in ("isolated", "chain"):
            isolated = mode == "isolated"
            payload = injections(h, ref) if isolated else x.tobytes()
            frames, end = capture(exe, digest, layer, mode, payload, workstation is not None)
            row_stats = {}
            archive = {}
            events = []
            initial = None
            for n, f in zip(POINTS, frames, strict=True):
                actual = decode(f, layer, n, ref[n])
                error = compare(actual, ref[n], row_stats, isolated)
                if error and initial is None:
                    initial = {"case": label, "mode": mode, "n": n, **error}
                event = {"n": n, "rows": len(actual["rows"]), "first": error}
                if n // 4 > 512:
                    event["reference_cutoff"] = cutoff(ref[n]["scores"])
                    event["rust_cutoff"] = cutoff(actual["scores"])
                events.append(event)
                archive.update({f"{n}_{k}": v for k, v in actual.items()})
            if isolated and "mask" in end:
                raise ValueError("unexpected mask")
            if not isolated and end.get("mask") != wanted and initial is None:
                initial = {
                    "case": label,
                    "mode": mode,
                    "field": "mask",
                    "expected": wanted,
                    "actual": end.get("mask"),
                }
            first = first or initial
            writer.publish(f"{label}-{mode}.npz", R["pack"](archive), 8 << 20)
            record = {
                "case": label,
                "mode": mode,
                "receipt": end,
                "points": events,
                "stats": row_stats,
                "first": initial,
            }
            if isolated:
                record["faults"] = checks
            summary.append(record)
            print(
                label,
                mode,
                len(frames),
                "errors",
                sum(v["errors"] for v in row_stats.values()),
                "first",
                initial,
                flush=True,
            )
    if (
        sha(Path(__file__)) != script
        or sha(exe) != digest
        or R["sources"]() != m["sources"]
        or sha(root / "reference.json") != expected
    ):
        raise ValueError("source changed during test")
    result = {
        "schema": "y07-qsa-cpu-v2",
        "reference": expected,
        ("workstation_exe" if workstation else "test_exe"): digest,
        "checker": script,
        "status": "PASS" if first is None else "FAIL",
        "first": first,
        "cases": summary,
        "selector": m["selector"],
        "tol": {
            "atol": 1e-5,
            "rtol": 1e-5,
            "exact": ["unrotated suffix", "rows", "positions", "input", "mask"],
        },
        "masks": sum(row["receipt"]["processed"] for row in summary if row["mode"] == "chain"),
        "artifacts": dict(writer.files),
    }
    writer.publish("report.json", W["encode"](result), 256 << 10, terminal=True)
    print(result["status"], result["masks"], sha(out / "report.json"))
    return int(first is not None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--sha256", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workstation", type=Path)
    args = ap.parse_args()
    raise SystemExit(run(args.reference, args.sha256, args.out, args.workstation))
