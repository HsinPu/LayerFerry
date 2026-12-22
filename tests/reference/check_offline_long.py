"""Cross-check cold and cached last-row arrays, not Rust or full Y03 state."""

import argparse
import hashlib
import io
import json
import runpy
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R = runpy.run_path(str(HERE / "offline_replay.py"))
require = R["require"]


def field(name, a, b):
    discrete = name.endswith(("_experts", "selected_rows")) or name == "ple_rows"
    require(a.dtype == b.dtype and a.dtype.kind in ("iu" if discrete else "f"), "dtype mismatch")
    if name.endswith("selected_rows"):
        require(a.dtype.kind == "i" and min(a.min(), b.min()) >= -1, "bad row")
        a, b = (np.sort(x[x >= 0]) for x in (a, b))
        require(all(np.unique(x).size == x.size for x in (a, b)), "duplicate selected row")
    require(a.shape == b.shape and a.size, "invalid shape")
    if a.dtype.kind == "f":
        require(np.isfinite(a).all() and np.isfinite(b).all(), "nonfinite")
        delta = np.abs(a.astype("f8") - b.astype("f8"))
        bad = delta > 1e-5 + 1e-5 * np.abs(a.astype("f8"))
        peak = float(delta.max())
    else:
        bad = a != b
        peak = None
    indices = np.flatnonzero(bad)
    first = None
    if indices.size:
        i = int(indices[0])
        first = {"field": name, "index": i, "cold": a.flat[i].item(), "cached": b.flat[i].item()}
    return {"first": first, "max_abs": peak, "errors": int(indices.size)}


def inspect_run(root, mode):
    path = root / "reference.json"
    pin = R["MODES"][mode]
    data = path.read_bytes()
    require(mode != "short" and hashlib.sha256(data).hexdigest() == pin, "manifest mismatch")
    cases = json.loads(data)["cases"]
    R["match"](cases, cases, mode)
    results = []
    for row in cases:
        raw = (root / row["file"]).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == row["sha256"], "payload mismatch")
        with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
            names = [k[2:] for k in arrays.files if k.startswith("a_")]
            require(
                len(names) == 61
                and len(arrays.files) == 122
                and set(arrays.files) == {s + "_" + k for k in names for s in "ab"},
                "missing fields",
            )
            stats = {k: field(k, arrays["a_" + k], arrays["b_" + k]) for k in names}
            require(
                all(int(arrays[k + "_logits"].argmax()) == row["next_id"] for k in "ab"),
                "argmax mismatch",
            )
        results.append(
            {
                "file": row["file"],
                "max_abs_logits": stats["logits"]["max_abs"],
                "errors": [s for s in stats.values() if s["errors"]],
            }
        )
    failed = [v["file"] for v in results if v["errors"]]
    return {"manifest": pin, "rows": results, "failed": failed, "passed": len(results) - len(failed)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("mode", choices=["native", "stable"])
    p.add_argument("out", type=Path)
    args = p.parse_args()
    require(
        args.out.is_absolute()
        and not args.out.resolve().is_relative_to(HERE.parents[1])
        and not args.out.resolve().is_relative_to(args.root.resolve()),
        "external report required",
    )
    result = inspect_run(args.root, args.mode)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(args.mode, result["passed"], result["failed"])
    raise SystemExit(int(bool(result["failed"])))
