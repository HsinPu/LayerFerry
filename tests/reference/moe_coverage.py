"""Independent sign-vector extension for all 32 experts in every Tiny layer."""

import argparse
import runpy
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
C = runpy.run_path(str(HERE / "check_moe_stages.py"))
H, W, sha = C["H"], C["W"], C["sha"]


def coverage(rows):
    seen = [set() for _ in range(8)]
    for row in rows:
        seen[row["layer"]].update(row["fields"]["top"][:8])
    if any(s != set(range(32)) for s in seen):
        raise ValueError("incomplete expert coverage")
    return [len(s) for s in seen]


def signs(code):
    return np.array([1 if code & (1 << i) else -1 for i in range(8)], dtype=np.float32)


def choose(t):
    # No candidate feedback. Maximize uncovered IDs, break equal gains by larger mask.
    sets = {i: set(H["route"](t["gate.weight"] @ signs(i))[1][:8]) for i in range(256)}
    seen = set()
    masks = []
    for _ in range(8):
        best = max(sets, key=lambda i: (len(sets[i] - seen), i))
        seen.update(sets.pop(best))
        masks.append(best)
    return masks


def run(out):
    meta = H["schema"]()
    scripts = {
        k: sha(HERE / k)
        for k in ("moe_coverage.py", "check_moe_stages.py", "check_qsa.py", "qsa_ref.py")
    }
    params = runpy.run_path(str(HERE / "check_moe.py"))["load"](H["N"]["MODEL"])
    masks = [choose(p) for p in params]
    rows = []
    for r in range(8):
        for i, t in enumerate(params):
            x = signs(masks[i][r])
            fields = H["formula"](t, x)
            wide = H["formula"](t, x, np.float64, fields["top"])
            if any(not np.allclose(v, wide[k], rtol=1e-5, atol=1e-5) for k, v in fields.items()):
                raise ValueError("FP64 disagreement")
            rows.append(
                {
                    "row": r,
                    "layer": i,
                    "x": x.tolist(),
                    "fields": {k: v.tolist() for k, v in fields.items()},
                }
            )
    coverage(rows)
    if not out.is_absolute() or out.resolve().is_relative_to(H["N"]["ROOT"]):
        raise ValueError("external output required")
    out.mkdir()
    ref = W["Writer"](out / "reference", "short")
    ref.publish("signs.json", W["encode"](rows), 8 << 20)
    meta.update(
        masks=masks,
        artifacts=dict(ref.files),
        generator=scripts["moe_coverage.py"],
        schema="moe-sign-v1",
    )
    ref.publish("reference.json", W["encode"](meta), 256 << 10, terminal=True)
    proof = sha(out / "reference/reference.json")
    print("sign reference", proof, flush=True)
    writer = W["Writer"](out / "candidate", "long")
    exe, digest = C["Q"]["build"]()
    stats = {}
    counts = {}
    for mode in ("isolated", "chain"):
        candidate = C["capture"](exe, [C["sample"](r, mode == "isolated") for r in rows])
        cases = candidate["cases"]
        writer.publish(mode + ".json", W["encode"](candidate), 8 << 20)
        stats[mode] = C["compare"](cases, rows)
        counts[mode] = coverage(cases)
    if (
        sha(exe) != digest
        or sha(out / "reference/reference.json") != proof
        or any(sha(HERE / p) != v for p, v in {**scripts, **meta["sources"]}.items())
    ):
        raise ValueError("source changed")
    for path, files in [("reference", meta["artifacts"]), ("candidate", writer.files)]:
        for name, item in files.items():
            C["Q"]["read_sealed"](out / path / name, item["sha256"], item["bytes"])
    ok = all(v["first"] is None for v in stats.values())
    report = {
        "schema": "moe-sign-control-v1",
        "reference": proof,
        "scripts": scripts,
        "test_exe": digest,
        "stats": stats,
        "coverage": counts,
        "artifacts": dict(writer.files),
        "status": "PASS" if ok else "FAIL",
    }
    writer.publish("report.json", W["encode"](report), 256 << 10, terminal=True)
    print(report["status"], counts, sha(out / "candidate/report.json"))
    if not ok:
        raise SystemExit(str(stats))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out)
