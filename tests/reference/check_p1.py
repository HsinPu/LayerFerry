"""V1: compare lf-p1-v1 to pinned samples and cross-check complete synthetic traces."""

import argparse
import csv
import hashlib
import json
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P = runpy.run_path(str(HERE / "p1_ref.py"))
CSV = ROOT / "docs/p1-reference.csv"
PIN = "28f331e989dce8d257c69d3e4f3e355168ce9bc937cd2808a53213250db13299"
PLANS = {"single": [1] * 13, "cut3": [3, 1, 4, 4, 1], "cut4": [4, 2, 7], "whole": [13]}


def digest(b):
    return hashlib.sha256(b).hexdigest()


def gold():
    raw = CSV.read_bytes().replace(b"\r\n", b"\n")
    if digest(raw) != PIN:
        raise ValueError("P1 CSV digest mismatch")
    rows = list(csv.DictReader(raw.decode("ascii").splitlines()))
    if len(rows) != 52:
        raise ValueError("missing P1 rows")
    return rows


def sample(rows, expected):
    if len(rows) != 52 or len(expected) != 52:
        raise ValueError("incomplete samples")
    first = None
    continuous = 0
    peak = 0.0
    errors = 0
    for i, (row, e) in enumerate(zip(rows, expected, strict=True)):
        pos, layer = divmod(i, 4)
        discrete = {
            "coordinate": (2,),
            "experts": (2,),
            "ple": (2,),
            "blocks": (min(2, (pos + 1) // 4) if layer == 3 else 0,),
        }
        if layer == 3:
            discrete["greedy"] = ()
        if any(row[k].dtype.kind not in "iu" or row[k].shape != shape for k, shape in discrete.items()):
            raise ValueError("invalid discrete sample")
        integers = [*row["coordinate"], *row["experts"], *row["ple"]]
        obs = {k: int(v) for k, v in zip(list(e)[:6], integers, strict=True)}
        obs["qsa_selected_full_blocks"] = " ".join(map(str, row["blocks"]))
        if layer == 3:
            obs["greedy_id"] = int(row["greedy"])
        for key, value in obs.items():
            if str(value) != e[key]:
                errors += 1
                if first is None:
                    first = {
                        "position": pos,
                        "layer": layer,
                        "field": key,
                        "expected": e[key],
                        "actual": value,
                    }
        floats = {
            "state_or_key_0": row["keys"][-1, 0] if layer == 3 else row["state"][0, 0, 0],
            "residual_0": row["residual"][0, 0],
        }
        if layer == 3:
            floats["logit_0"] = row["logits"][0]
        for key, v in floats.items():
            actual = float(v)
            ref = float(e[key])
            delta = abs(actual - ref)
            continuous += 1
            peak = max(peak, delta)
            if not np.isfinite(actual):
                raise ValueError("nonfinite sample")
            if delta > 1e-5 + 1e-5 * abs(ref):
                errors += 1
                if first is None:
                    first = {
                        "position": pos,
                        "layer": layer,
                        "field": key,
                        "expected": ref,
                        "actual": actual,
                    }
    return {
        "first": first,
        "errors": errors,
        "rows": len(rows),
        "continuous": continuous,
        "max_abs": peak,
    }


def control(name, first):
    if first is None or (first["position"], first["layer"]) != P["FAULTS"][name]:
        raise ValueError("missing or misplaced P1 fault: " + name)


def compare(rows, ref):
    if len(rows) != 52 or len(ref) != 52:
        raise ValueError("missing frame")
    first = None
    errors = 0
    total = 0
    peaks = {}
    relative = {}
    for i, (actual, expected) in enumerate(zip(rows, ref, strict=True)):
        if set(actual) != set(expected):
            raise ValueError("incomplete fields")
        for name, b in expected.items():
            a = actual[name]
            total += a.size
            if (
                a.shape != b.shape
                or a.dtype.kind != b.dtype.kind
                or not np.isfinite(a).all()
                or not np.isfinite(b).all()
            ):
                raise ValueError(f"invalid {name}")
            if b.dtype.kind == "f":
                y = b.astype("f8")
                diff = np.abs(a.astype("f8") - y)
                bad = diff > 1e-5 + 1e-5 * abs(y)
                peaks[name] = max(peaks.get(name, 0.0), float(np.max(diff, initial=0)))
                rel = np.divide(diff, abs(y), out=np.zeros_like(diff), where=y != 0)
                relative[name] = max(relative.get(name, 0.0), float(np.max(rel, initial=0)))
            else:
                bad = a != b
            errors += int(np.count_nonzero(bad))
            if first is None and np.any(bad):
                ix = tuple(np.argwhere(bad)[0])
                first = {
                    "position": i // 4,
                    "layer": i % 4,
                    "field": name,
                    "index": list(map(int, ix)),
                    "expected": b[ix].item(),
                    "actual": a[ix].item(),
                }
    return {
        "first": first,
        "errors": errors,
        "elements": total,
        "max_abs": max(peaks.values()),
        "peaks": peaks,
        "max_relative_nonzero": relative,
    }


def encode(obj):
    return (json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def freeze(rows):
    # Store full bit patterns, including empty masks and scalar shape.
    return encode(
        [
            {k: [v.dtype.str, list(v.shape), v.tobytes(order="C").hex()] for k, v in row.items()}
            for row in rows
        ]
    )


def verify(out):
    if not out.is_absolute() or out.resolve().is_relative_to(ROOT):
        raise ValueError("external output required")
    expected = gold()
    out.mkdir()
    files = {}

    def save(name, data):
        path = out / name
        with path.open("xb") as stream:
            stream.write(data)
        if path.read_bytes() != data:
            raise ValueError("write mismatch")
        files[name] = digest(data)

    def sources():
        return {p.name: digest(p.read_bytes()) for p in [HERE / "p1_ref.py", Path(__file__), CSV]}

    start = sources()
    run = P["run"]
    ref = run([13])
    baseline = freeze(ref)
    stats = sample(ref, expected)
    save("reference.json", baseline)
    save(
        "manifest.json",
        encode(
            {
                "schema": "lf-p1-v1",
                "inputs": P["IDS"],
                "sources": start,
                "csv": PIN,
                "reference": digest(baseline),
                "numpy": np.__version__,
                "python": sys.version.split()[0],
            }
        ),
    )
    ok = stats["first"] is None and stats["continuous"] == 117
    checks = {}
    controls = {}
    for key, params in [("fp64", {"dtype": np.float64}), ("reduce", {"variant": "reduce"})]:
        result = run([13], **params)
        details = compare(result, ref)
        points = sample(result, expected)
        checks[key] = {"full": details, "csv": points}
        ok &= not details["errors"] and not points["errors"]
        save(key + ".json", freeze(result))
    schedules = {}
    for name, plan in PLANS.items():
        for retry in (None, 3, 8, 12):
            result = run(plan, retry=retry)
            detail = compare(result, ref)
            same = freeze(result) == baseline
            schedules[f"{name}-{retry}"] = {
                "plan": plan,
                "retry": retry,
                "same_bytes": same,
                "first": detail["first"],
            }
            ok &= same and not detail["errors"]
    for fault in P["FAULTS"]:
        result = run([13], fault=fault)
        first = sample(result, expected)["first"]
        control(fault, first)
        controls[fault] = first
    if start != sources() or any(digest((out / k).read_bytes()) != v for k, v in files.items()):
        raise ValueError("changed evidence")
    report = {
        "status": "PASS" if ok else "FAIL",
        "samples": stats,
        "cross": checks,
        "schedules": schedules,
        "controls": controls,
        "files": dict(files),
    }
    save("report.json", encode(report))
    print(report["status"], len(ref), stats["continuous"], len(controls), files["report.json"])
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    verify(parser.parse_args().out)
