"""Check the Y07 embedding and normalization stations in the CPU-only test graph."""

import argparse
import json
import os
import runpy
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R = runpy.run_path(str(HERE / "norm_ref.py"))
Q = runpy.run_path(str(HERE / "check_qsa.py"))
ROOT, W, sha = R["ROOT"], R["W"], R["sha"]
SPEC = R["sites"]()


def field(actual, expected, exact=False):
    if (
        not isinstance(actual, list)
        or not actual
        or not all(
            isinstance(row, list) and all(type(x) in (int, float) for x in row) for row in actual
        )
    ):
        raise ValueError("bad matrix")
    a, b = (np.asarray(t, dtype="<f4") for t in (actual, expected))
    if (
        a.shape != b.shape
        or a.ndim != 2
        or not a.size
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("shape or nonfinite")
    delta = np.abs(a.astype("f8") - b.astype("f8"))
    scale = np.abs(b.astype("f8"))
    bad = a != b if exact else delta > 1e-5 + 1e-5 * scale
    first = None
    if np.any(bad):
        row, col = map(int, np.argwhere(bad)[0])
        first = {
            "row": row,
            "column": col,
            "actual": float(a[row, col]),
            "expected": float(b[row, col]),
        }
    return first, {
        "shape": list(a.shape),
        "max_abs": float(delta.max()),
        "max_rel": float(np.divide(delta, scale, out=np.zeros_like(delta), where=scale != 0).max()),
        "errors": int(np.count_nonzero(bad)),
    }


def coordinate(name, call):
    # Index K is emitted only after the fourth token, not at position zero.
    n = SPEC[name][3]
    if not 0 <= call < n:
        raise ValueError("invalid RMSNorm coordinate")
    return (3, 0) if n == 1 else divmod(call, n // 4)


def prepare(root, digest):
    if not root.is_absolute() or root.resolve().is_relative_to(ROOT) or root.is_symlink():
        raise ValueError("external reference required")
    read = Q["read_sealed"]
    info = json.loads(read(root / "reference.json", digest, 256 << 10))
    if not isinstance(info, dict) or {p.name for p in root.iterdir()} != {
        "reference.json",
        "stations.json",
    }:
        raise ValueError("invalid reference files")
    artifacts = info.pop("artifacts", None)
    if info != R["schema"]() or not isinstance(artifacts, dict) or set(artifacts) != {"stations.json"}:
        raise ValueError("invalid reference schema")
    meta = artifacts["stations.json"]
    data = read(root / "stations.json", meta["sha256"], 4 << 20)
    if len(data) != meta["bytes"]:
        raise ValueError("invalid station size")
    frozen = json.loads(data)
    params, table = R["weights"]()
    sites = {}
    for name, v in frozen["original"].items():
        site = dict(v)
        for key in ("x", "y", "raw", "gamma", "z", "upstream"):
            site[key] = np.asarray(v[key], dtype="<f4")
        if not site["direct"] and not site["z"].size:
            site["z"] = site["z"].reshape(0, SPEC[name][0])
        sites[name] = site
    if R["seal"](sites, params, table) != data:
        raise ValueError("unreproducible reference")
    # Derive control ID 43 directly from the pinned table before launching Rust.
    frozen["control43"] = R["embedding"](table, [43]).tolist()
    return frozen, meta


def packet(ref):
    # Rust already owns the weights for the original graph. No gamma or answer is supplied.
    return W["encode"](
        {
            name: {
                "frozen": ref["original"][name]["x"],
                "formula": ref["formula"][name]["x"],
                "raw": ref["formula"][name]["raw"],
            }
            for name in SPEC
        }
    )


def control(name, changed, expected, row):
    diff, _ = field(changed, expected, exact=(name == "wrong_row"))
    if diff is None or diff["row"] != row:
        raise ValueError(f"wrong first difference: {name}")
    return diff


def decode(data, receipt):
    prefix = b"LFNORM1:"
    if len(data) > (5 << 20) or data.count(prefix) != 1:
        raise ValueError("missing or repeated norm capture")
    obj = json.loads(data.split(prefix, 1)[1].split(b"\n", 1)[0])
    if not isinstance(obj, dict) or W["encode"](obj.get("receipt")) != W["encode"](receipt):
        raise ValueError("bad norm receipt")
    return obj


def expected_receipt(ref):
    return {
        "model": Q["MODEL_ID"],
        "layout": Q["LAYOUT"],
        "input": W["digest"](packet(ref)),
        "ids": R["IDS"],
        "boundary": R["BOUNDARY"],
        "invalid": 248320,
    }


def capture(ref, exe, digest):
    name = "runtime::executor::diagnostics::norm::y07_norm_station_stream"
    proc = subprocess.run(
        [str(exe), "--ignored", "--exact", name, "--nocapture"],
        cwd=ROOT,
        env={**os.environ, "LF_NORM_STREAM": "1"},
        input=packet(ref),
        stdout=subprocess.PIPE,
        timeout=90,
        check=True,
    )
    if sha(exe) != digest or b"1 passed; 0 failed" not in proc.stdout:
        raise ValueError("changed test executable or no passing probe")
    return decode(proc.stdout, expected_receipt(ref))


def check_omission(changed, formula, group):
    # Verify the injected computation as well as the first differing position.
    x = np.asarray(formula["x"][3], dtype=np.float64).reshape(-1, group)
    w = np.asarray(formula["gamma"][3], dtype=np.float64)
    expected = (x / np.sqrt(np.mean(x * x, axis=1, keepdims=True))).reshape(-1) * w
    if field([changed], [expected.tolist()])[0]:
        raise ValueError("not an epsilon omission")
    altered = list(formula["y"])
    altered[3] = changed
    return control("no_eps", altered, formula["y"], 3)


def compare(data, ref):
    if (
        set(data) != {"embeddings", "invalid", "wrong_row", "sites", "receipt"}
        or set(data["sites"]) != set(SPEC)
        or set(data["embeddings"]) != {"original", "formula"}
        or data["receipt"] != expected_receipt(ref)
    ):
        raise ValueError("incomplete norm observation")
    invalid = data["invalid"]
    if (
        invalid.get("category"),
        invalid.get("code"),
        invalid.get("phase"),
        invalid.get("outer_exit"),
        invalid.get("argument"),
    ) != ("INPUT", "OPTION_CONFLICT", "preflight", 2, "--ids"):
        raise ValueError("no invalid token rejection")
    faults = []
    controls = []
    embeddings = {}
    for source, values in ref["embeddings"].items():
        diff, embeddings[source] = field(data["embeddings"][source], values, True)
        if diff:
            faults.append(
                (
                    (-1, diff["row"]),
                    {"site": "embed_tokens", "field": source, "id": R["BOUNDARY"][diff["row"]], **diff},
                )
            )
    if field([data["wrong_row"]], ref["control43"], True)[0]:
        raise ValueError("wrong-row control did not read token 43")
    swapped = list(ref["embeddings"]["original"])
    swapped[1] = data["wrong_row"]
    controls.append(
        {
            "site": "embed_tokens",
            "fault": "wrong_row",
            "id": 42,
            **control("wrong_row", swapped, ref["embeddings"]["original"], 1),
        }
    )
    stats = {}
    for rank, (name, (width, group, direct, count)) in enumerate(SPEC.items()):
        obs = data["sites"][name]
        cold = ref["original"][name]
        formula = ref["formula"][name]
        if (
            set(obs)
            != {
                "width",
                "group",
                "direct",
                "gamma",
                "isolated",
                "formula",
                "formula_gamma",
                "no_eps",
                "gate0",
                "chain_x",
                "chain_y",
            }
            or obs["direct"] is not direct
            or obs["width"] != width
            or obs["group"] != group
            or (not direct and obs["gate0"] is not None)
        ):
            raise ValueError(f"wrong norm identity or grouping: {name}")
        checks = {
            "gamma": ([obs["gamma"]], [cold["gamma"]]),
            "isolated": (obs["isolated"], cold["y"]),
            "chain_x": (obs["chain_x"], cold["x"]),
            "chain_y": (obs["chain_y"], cold["y"]),
            "formula_gamma": (obs["formula_gamma"], formula["gamma"]),
            "formula": (obs["formula"], formula["y"]),
        }
        if direct:
            checks["gate0"] = (obs["gate0"], formula["gate0"])
        fields = {}
        for step, (key, (actual, target)) in enumerate(checks.items()):
            diff, fields[key] = field(actual, target, key in ("gamma", "formula_gamma"))
            if diff:
                is_formula = key in ("formula", "formula_gamma", "gate0")
                row = diff["row"]
                pos, head = (row, 0) if is_formula else coordinate(name, row)
                detail = {
                    "site": name,
                    "position": pos,
                    "head": head,
                    "group": diff["column"] // group,
                    "field": key,
                    **diff,
                }
                faults.append(((int(is_formula), pos, rank, head, step), detail))
        # The tiny-amplitude row makes omission observable even for unit weights.
        controls.append(
            {"site": name, "fault": "no_eps", **check_omission(obs["no_eps"], formula, group)}
        )
        stats[name] = {
            "width": width,
            "group": group,
            "direct": direct,
            "calls": count,
            "fields": fields,
        }
    return {
        "first": min(faults, key=lambda pair: pair[0])[1] if faults else None,
        "stations": stats,
        "embeddings": embeddings,
        "controls": controls,
        "invalid": invalid,
    }


def run(root, expected, out):
    scripts = {k: sha(HERE / k) for k in ("check_norm.py", "check_qsa.py", "qsa_ref.py")}
    ref, meta = prepare(root, expected)
    if out.resolve().is_relative_to(root.resolve()):
        raise ValueError("candidate inside reference")
    writer = W["Writer"](out, "short")
    exe, digest = Q["build"]()
    data = capture(ref, exe, digest)
    writer.publish("candidate.json", W["encode"](data), 5 << 20)
    report = compare(data, ref)
    report.update(
        schema="y07-norm-cpu-v1",
        status="FAIL" if report["first"] else "PASS",
        scripts=scripts,
        reference=expected,
        test_exe=digest,
        receipt=data["receipt"],
        artifacts=dict(writer.files),
    )
    if any(sha(HERE / k) != s for k, s in scripts.items()) or sha(exe) != digest:
        raise ValueError("runner changed")
    verify, _ = prepare(root, expected)
    if verify != ref or sha(root / "stations.json") != meta["sha256"]:
        raise ValueError("reference changed")
    for name, entry in writer.files.items():
        Q["read_sealed"](out / name, entry["sha256"], entry["bytes"])
    writer.publish("report.json", W["encode"](report), 256 << 10, terminal=True)
    print(report["status"], len(report["stations"]), len(report["controls"]), sha(out / "report.json"))
    if report["first"]:
        raise SystemExit(str(report["first"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--sha256", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    run(args.reference, args.sha256, args.out)
