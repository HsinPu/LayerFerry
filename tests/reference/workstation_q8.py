"""Y11 short oracle runs before the workstation CPU candidate, never via cargo test."""

import hashlib
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np

Q = runpy.run_path(str(Path(__file__).with_name("quant.py")))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(raw, words, decoded, refs):
    if not raw.startswith(b"LFQ8:") or len(raw.splitlines()) != 1 or len(raw) > 32 << 20:
        raise ValueError("invalid Y11 frame")
    data = json.loads(raw[5:])
    Q["compare_codes"](data, words, decoded)
    vector = ((np.arange(128, dtype=np.float32) * 17 + 3) % 31 - 15) / 16
    expected = (decoded @ vector).reshape(-1, 8)
    actual = np.asarray(data["matvec"], dtype=np.float32)
    if (
        actual.shape != (256, 8)
        or not np.isfinite(actual).all()
        or not np.allclose(actual, expected, atol=1e-5, rtol=1e-5)
    ):
        raise ValueError("invalid down matvec")
    result = Q["compare"](data, refs)
    return dict(
        result,
        model=data["model"],
        layout=data["layout"],
        blocks=len(words),
        bytes=words.nbytes,
        experts=len(actual),
        matvec_max_abs=float(np.max(abs(actual - expected))),
        code_sha256=Q["CODES"],
        resident=data["resident"],
        fp32_resident=data["fp32_resident"],
    )


def main(exe, out):
    if not exe.is_absolute() or not out.is_absolute() or out.resolve().is_relative_to(Q["ROOT"]):
        raise ValueError("external path required")
    out.mkdir()
    before = digest(exe)
    words, decoded = Q["oracle"]()
    refs = Q["evaluate"](decoded)
    frame = out / "capture.bin"
    with frame.open("xb") as f:
        subprocess.run(
            [exe, "lab", "y11", "short"],
            cwd=Q["ROOT"],
            stdout=f,
            check=True,
            timeout=120,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"),
        )
    if digest(exe) != before or frame.stat().st_size > 32 << 20:
        raise ValueError("changed exe or excessive frame")
    report = check(frame.read_bytes(), words, decoded, refs)
    report.update(exe=before, frame=digest(frame), checker=digest(Path(__file__)), status="PASS")
    with (out / "report.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, allow_nan=False, sort_keys=True)
    print("Y11 short PASS", report["blocks"], report["experts"], report["checkpoints"])


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
