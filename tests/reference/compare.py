"""Compare the Rust executable against a precomputed independent CPU reference."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_cases(meta):
    if (meta["selector"] not in {"native", "stable-index-v1"}
            or (meta["device"], meta["dtype"], meta["threads"]) != ("cpu", "float32", 1)
            or meta["model_source"] != "9ff17dd92320b081b148e2352faa71d75ced1ae7f091bd5929bbba84869bc947"):
        raise ValueError("unexpected reference configuration")
    names = {f"{name}-0.npz" for name in
             ("one", "ple", "separator", "other-stop", "bounds", "prompt", "replay-prefix")}
    names.update(f"{name}-{i}.npz" for name in ("greedy-one", "greedy-ple", "greedy") for i in range(8))
    if meta["extended"]:
        names.update(f"length-{n}-0.npz" for n in
                     (4, 5, 9, 10, 255, 256, 257, 511, 512, 513, 2047, 2048, 2049, 2050, 2051, 2052, 2053, 4096))
    if meta["long_decode"]:
        names.add("long-decode-127.npz")
    if len(meta["cases"]) != len(names) or {case["file"] for case in meta["cases"]} != names:
        raise ValueError("incomplete or duplicate checkpoint set")
    for case in meta["cases"]:
        step = max(0, len(case["generated"]) - 1)
        if case["file"] != f"{case['name']}-{step}.npz" or len(case["scores"]) != len(case["generated"]):
            raise ValueError("invalid checkpoint identity or score count")
        if case["name"] == "long-decode" and (len(case["prompt"]), len(case["generated"])) != (4096, 128):
            raise ValueError("truncated long decode")


def compare(args):
    meta = json.loads((args.reference / "reference.json").read_text(encoding="utf-8"))
    if not meta["cases"] or meta["generator"] != sha(Path(__file__).with_name("generate.py")):
        raise ValueError("missing cases or reference source mismatch")
    check_cases(meta)
    exe = args.exe.resolve(strict=True)
    if args.report:
        dest = args.report.resolve()
        if not args.report.is_absolute() or any(dest.is_relative_to(p.resolve()) for p in
                (args.reference, args.model, Path(__file__).parents[2])):
            raise ValueError("use a fresh absolute report path outside the checkout, reference and model")
    digest = sha(exe)
    failures = []
    summary = {"reference": sha(args.reference / "reference.json"), "exe": digest, "selector": meta["selector"],
               "cases": len(meta["cases"]), "max_abs_logits": 0., "max_abs_layer": 0., "max_abs_score": 0.,
               "rows": [], "failures": failures}
    for case in meta["cases"]:
        path = args.reference / case["file"]
        if path.parent != args.reference or sha(path) != case["sha256"]:
            raise ValueError("bad reference member")
        prompt, expected, chunk = case["prompt"], case["generated"], case["chunk"]
        run = subprocess.run([str(exe), "tiny", "infer", "--model-dir", str(args.model.resolve(strict=True)),
                              "--ids", ",".join(map(str, prompt)), "--chunk-size", str(chunk),
                              "--max-new-tokens", str(len(expected)), "--trace", "--logits"],
                             timeout=180, capture_output=True)
        if run.returncode:
            raise RuntimeError(run.stderr.decode("utf-8", "replace"))
        got = json.loads(run.stdout)
        pos = len(prompt) + max(0, len(expected) - 1)
        forwards = (len(prompt) + chunk - 1) // chunk + max(0, len(expected) - 1)
        label = case["file"]
        predictions = got["predictions"]
        if (got["backend"] != "rust-cpu-fp32" or got["prompt_tokens"] != len(prompt)
                or got["stop_reason"] != ("length" if expected else "observe")
                or [p["id"] for p in predictions] != (expected or [case["next_id"]])
                or [p["position"] for p in predictions] != list(range(len(prompt) - 1, pos))
                or got["quant_layout_digest"] != "187b93f87f0f385e50ce3fb097314923b8d9cc6f6219a1cce80c0b8c1fa0f0f9"
                or got["generated_ids"] != expected or got["processed"] != pos or got["forwards"] != forwards
                or got["predictions"][-1]["id"] != case["next_id"] or got["trace"]["position"] != pos - 1
                or got["logits_count"] != 248320 or len(got["logits"]) != 248320
                or got["model_id"] != "74bfd7f35cdb65070ed6c61a334c56d3e4fc4e198c0ef1f3f853234771e39805"):
            failures.append([label, "generation or identity"])
        if expected:
            scores = np.asarray([p["score"] for p in predictions], dtype=np.float32)
            target = np.asarray(case["scores"], dtype=np.float32)
            if scores.shape != target.shape or not np.allclose(scores, target, rtol=1e-5, atol=1e-5):
                failures.append([label, "selected scores"])
            elif scores.size:
                summary["max_abs_score"] = max(summary["max_abs_score"], float(np.max(np.abs(scores - target))))
        trace = got["trace"]
        actual = {"logits": got["logits"], "ple_rows": trace["ple_rows"], "hidden": trace["hidden"]}
        if len(trace["layers"]) != 8:
            raise RuntimeError("incomplete trace")
        for i, layer in enumerate(trace["layers"]):
            actual.update({f"{i}_{key}": value for key, value in layer.items()})
        if len(actual) != 61:
            raise RuntimeError("missing comparisons")
        row = dict(file=label, next_id=case["next_id"], length=pos, max_abs_logits=0., max_abs_layer=0.)
        with np.load(path, allow_pickle=False) as values:
            for key, raw in actual.items():
                for side in ["a", "b"]:
                    ref = values[f"{side}_{key}"]
                    if key.endswith("selected_rows"):
                        # Native selection reports ranked groups and padding. Rust gathers in position order.
                        ref = np.sort(ref[ref >= 0])
                    x = np.asarray(raw)
                    if np.issubdtype(ref.dtype, np.integer):
                        if not np.issubdtype(x.dtype, np.integer):
                            raise ValueError(f"expected discrete field: {key}")
                    else:
                        x = x.astype(ref.dtype)
                    if x.shape != ref.shape:
                        failures.append([label, side, key, "shape", list(x.shape), list(ref.shape)])
                    elif np.issubdtype(ref.dtype, np.integer):
                        if not np.array_equal(x, ref):
                            i = int(np.flatnonzero(x != ref)[0])
                            failures.append([label, side, key, i, int(x.flat[i]), int(ref.flat[i])])
                    else:
                        if not (np.isfinite(x).all() and np.isfinite(ref).all()):
                            raise RuntimeError(f"non-finite {label}, {key}")
                        diff = np.abs(x - ref)
                        maximum = "max_abs_logits" if key == "logits" else "max_abs_layer"
                        row[maximum] = max(row[maximum], float(diff.max()))
                        summary[maximum] = max(summary[maximum], row[maximum])
                        bad = np.flatnonzero(diff > 1e-5 + 1e-5 * np.abs(ref))
                        if len(bad):
                            i = int(bad[0])
                            failures.append([label, side, key, i, float(x.flat[i]), float(ref.flat[i]), len(bad)])
        summary["rows"].append(row)
        print(label, row["max_abs_logits"], row["max_abs_layer"], "failures", len(failures), flush=True)
    if sha(exe) != digest:
        raise RuntimeError("executable changed")
    summary["failed_cases"] = sorted({failure[0] for failure in failures})
    summary["passed"] = summary["cases"] - len(summary["failed_cases"])
    if args.report:
        with args.report.open("x", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    print({k: v for k, v in summary.items() if k not in ("rows", "failures")})
    if failures:
        raise SystemExit(f"{len(failures)} differences, first: {failures[0]}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--exe", required=True, type=Path)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--reference", required=True, type=Path)
    p.add_argument("--report", type=Path)
    compare(p.parse_args())
