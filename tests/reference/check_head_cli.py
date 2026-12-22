"""Check the frozen release CLI at each independent upstream prefix, not a test binary."""

import argparse
import json
import runpy
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
C = runpy.run_path(str(HERE / "check_head.py"))
Q, W, H = C["Q"], C["W"], C["H"]


def validate(result, n, chunk):
    expected = {
        "backend": "rust-cpu-fp32",
        "model_id": Q["MODEL_ID"],
        "quant_layout_digest": Q["LAYOUT"],
        "stop_reason": "observe",
        "generated_ids": [],
        "prompt_tokens": n,
        "processed": n,
        "forwards": (n + chunk - 1) // chunk,
        "logits_count": C["V"],
    }
    if any(result.get(k) != v for k, v in expected.items()):
        raise ValueError("wrong CLI run")
    trace = result["trace"]
    (pred,) = result["predictions"]
    if len(trace["layers"]) != 8 or pred["position"] != n - 1 or trace["position"] != n - 1:
        raise ValueError("wrong CLI row")
    scores = C["vector"](result["logits"], C["V"])
    best = int(scores.argmax())
    if best != pred["id"] or C["vector"]([pred["score"]], 1)[0] != scores[best]:
        raise ValueError("invalid CLI prediction")
    return C["vector"](trace["hidden"], 8), scores


def run(exe, root, digest, out):
    if not exe.is_absolute() or exe.is_symlink() or out.resolve().is_relative_to(root.resolve()):
        raise ValueError("separate frozen CLI and output required")
    ref = C["prepare"](root, digest)
    identity = C["sha"](exe)
    writer = W["Writer"](out, "long")
    rows = []
    ids = H["N"]["IDS"]
    for n in range(1, len(ids) + 1):
        baseline = None
        for chunk in sorted({1, n, 3 if n == 4 else n}):
            cmd = [
                str(exe),
                "tiny",
                "infer",
                "--model-dir",
                str(H["N"]["MODEL"]),
                "--ids",
                ",".join(map(str, ids[:n])),
                "--max-new-tokens",
                "0",
                "--chunk-size",
                str(chunk),
                "--trace",
                "--logits",
            ]
            result = json.loads(subprocess.check_output(cmd, cwd=H["N"]["ROOT"], timeout=60))
            hidden, scores = validate(result, n, chunk)
            detail = C["compare"](scores, ref["logits"][n - 1])
            if detail["first"] or not np.allclose(hidden, ref["hidden"][n - 1], atol=1e-5, rtol=1e-5):
                raise ValueError(f"CLI prefix {n}, chunk {chunk}: {detail}")
            raw = scores.tobytes()
            stamp = (hidden.tobytes(), raw)
            if baseline is not None and baseline != stamp:
                raise ValueError("different split projection")
            if baseline is None:
                writer.publish(f"prefix-{n}.f32", raw, C["V"] * 4)
            baseline = stamp
            rows.append(
                {
                    "n": n,
                    "chunk": chunk,
                    "forwards": result["forwards"],
                    "hidden": hidden.tolist(),
                    "id": int(scores.argmax()),
                    "digest": W["digest"](raw),
                    **detail,
                }
            )
    if C["sha"](exe) != identity:
        raise ValueError("CLI changed")
    C["prepare"](root, digest)
    report = {
        "schema": "head-cli-v1",
        "status": "PASS",
        "exe": identity,
        "reference": digest,
        "rows": rows,
        "artifacts": dict(writer.files),
        "checker": C["sha"](Path(__file__)),
    }
    writer.publish("report.json", W["encode"](report), 256 << 10, terminal=True)
    print("PASS", len(ids), len(rows), C["sha"](out / "report.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--exe", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.exe, args.reference, args.sha256, args.out)
