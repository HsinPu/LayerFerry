"""Frozen pre-RoPE vectors; full outputs are never sent to Rust."""

import hashlib
import io
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np

PIN = "06bcbca813b32f5f5ddaf93196719f6a65d7959f470d76db83cc82a7a434cd61"
Q = runpy.run_path(str(Path(__file__).with_name("qsa_ref.py")))


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def require(test, message):
    if not test:
        raise ValueError(message)


def inputs(base):
    folder = base / "v019-y07-01/reference-v2"
    raw = (folder / "reference.json").read_bytes()
    require(digest(raw) == PIN, "wrong RoPE source")
    artifacts = json.loads(raw)["artifacts"]
    rows = []
    for kind in ("upstream", "formula"):
        for layer in (3, 7):
            name = f"{kind}-{layer}.npz"
            data = (folder / name).read_bytes()
            require(digest(data) == artifacts[name]["sha256"], "wrong RoPE tensor")
            with np.load(io.BytesIO(data), allow_pickle=False) as tensors:
                for pos in (0, 1, 255, 256):
                    for before, after in [("q_norm", "q"), ("norm_k", "k"), ("index_norm", "index_q")]:
                        x = tensors[f"{pos + 1}_{before}"]
                        y = tensors[f"{pos + 1}_{after}"]
                        require(
                            np.array_equal(Q["rotate"](x[None], [[pos] * 3])[0], y), "reference drift"
                        )
                        for i, (a, b) in enumerate(zip(x, y, strict=True)):
                            rows.append((f"{kind}/{layer}/{pos}/{after}/{i}", a, b))
    return b"".join(x.astype("<f4").tobytes() for _, x, _ in rows), rows


def check(raw, rows):
    require(len(raw) == sum(x.nbytes for _, x, _ in rows) + 3 * 128 * 4, "wrong frame length")

    def compare(x, y, z):
        require(np.isfinite(z).all() and x[16:].tobytes() == z[16:].tobytes(), "suffix or nonfinite")
        diff = abs(y - z)
        bad = np.flatnonzero(diff > 1e-5 + 1e-5 * abs(y))
        return (int(bad[0]) if len(bad) else None, float(diff.max()))

    offset = 0
    maximum = 0.0
    first = None
    for label, x, y in rows:
        z = np.frombuffer(raw, "<f4", x.size, offset)
        offset += x.nbytes
        idx, peak = compare(x, y, z)
        maximum = max(peak, maximum)
        if idx is not None and first is None:
            first = [label, idx]
    x = rows[-1][1]
    controls = {}
    for i, (label, axes) in enumerate(
        [("mixed", [1, 2, 3]), ("swap", [1, 2, 3]), ("reset", [256] * 3)]
    ):
        y = Q["rotate"](x[None], [axes])[0]
        z = np.frombuffer(raw, "<f4", 128, offset + i * 512)
        idx, peak = compare(x, y, z)
        if not i:
            fp64 = x.astype("f8")
            angles = np.array([1, 2, 3, 1, 2, 3, 1, 2]) / 10_000_000.0 ** (np.arange(8) / 8)
            pairs = (x[:8].astype("f8") + 1j * x[8:16]) * np.exp(1j * angles)
            fp64[:8] = pairs.real
            fp64[8:16] = pairs.imag
            require(idx is None and compare(x, fp64, z)[0] is None, "mixed-axis rotation")
        else:
            wrong = [1, 3, 2] if i == 1 else [0, 0, 0]
            require(
                idx == (1 if i == 1 else 0)
                and compare(x, Q["rotate"](x[None], [wrong])[0], z)[0] is None,
                "fault not localized",
            )
            controls[label] = idx
    return {
        "vectors": len(rows),
        "max_abs": maximum,
        "first": first,
        "controls": controls,
        "status": "PASS" if first is None else "FAIL",
    }


def run(exe, base, out):
    require(
        out.is_absolute() and not out.resolve().is_relative_to(Path(__file__).resolve().parents[2]),
        "external output",
    )
    packet, rows = inputs(base)
    out.mkdir()
    pin = digest(exe.read_bytes())
    cmd = [str(exe), "lab", "y07", "rope"]
    for bad in [packet[:-1], packet + b"x", b"x" + packet[1:]]:
        result = subprocess.run(cmd, input=bad, capture_output=True, timeout=20, check=False)
        require(result.returncode == 2 and not result.stdout, "invalid input accepted")
    raw = subprocess.run(
        cmd,
        input=packet,
        stdout=subprocess.PIPE,
        timeout=60,
        check=True,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"),
    ).stdout
    result = check(raw, rows)
    require(digest(exe.read_bytes()) == pin, "changed EXE")
    with (out / "frame.bin").open("xb") as f:
        f.write(raw)
    result.update(
        workstation_exe=pin,
        checker=digest(Path(__file__).read_bytes()),
        reference=PIN,
        artifacts={"frame.bin": {"bytes": len(raw), "sha256": digest(raw)}},
    )
    with (out / "report.json").open("x") as f:
        json.dump(result, f, allow_nan=False)
    print(result["status"], result["vectors"], result["controls"])
    return int(result["first"] is not None)


if __name__ == "__main__":
    sys.exit(run(*map(Path, sys.argv[1:])))
