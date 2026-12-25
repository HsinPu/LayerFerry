"""Compare the Rust policy against measured native membership, not rankings."""

import argparse
import os
import runpy
import struct
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TRACE = runpy.run_path(str(HERE / "qsa_native_trace.py"))
MARK = b"LFQSEL1:"


def need(ok, why):
    if not ok:
        raise ValueError("QSA replay: " + why)


def frame(visible, row):
    return struct.pack("<II", visible, len(row)) + np.asarray(row, dtype="<f4").tobytes()


def child(exe, args, frames, expected, old_shape=False):
    prefix = b"" if old_shape else MARK + struct.pack("<I", len(frames))
    p = subprocess.run(
        [exe, *args],
        input=prefix + b"".join(frames),
        capture_output=True,
        timeout=95,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"},
        check=False,
    )
    want = b"".join(expected)
    need(p.returncode == 0 and not p.stderr, f"selector exit {p.returncode}: {p.stderr[:200]!r}")
    need(len(p.stdout) == len(want), "wrong output length")
    offset = 0
    for i, item in enumerate(expected):
        actual = p.stdout[offset : offset + len(item)]
        offset += len(item)
        need(actual == item, f"membership mismatch at record {i}")
    return TRACE["sha"](p.stdout)


def synthetic():
    import torch

    torch.set_num_threads(1)
    rng = np.random.default_rng(47001)
    for width in range(513, 1057):
        gap = np.r_[np.ones(511), np.float32(-0.0), np.nextafter(np.float32(0), np.float32(1))]
        samples = [(513, gap), (width, np.zeros(width)), (width, rng.integers(0, 11, width))]
        for visible, row in samples:
            scores = np.pad(np.asarray(row, dtype="<f4"), (0, width - visible), constant_values=-np.inf)
            chosen = np.sort(torch.topk(torch.from_numpy(scores), 512).indices.numpy().astype("<u2"))
            yield frame(visible, scores), chosen.tobytes()


def binary_path(path):
    resolved = path.resolve(strict=True)
    need(resolved.is_file(), "expected regular executable: " + str(resolved))
    return resolved


def replay(exe, base, trace, seal, out, stl=None):
    out = TRACE["check_output"](base, out)
    need(out.parent == trace.parent.resolve(), "invalid evidence destination")
    read, sha = TRACE["read"], TRACE["sha"]
    need(isinstance(seal, str) and len(seal) == 64, "trace seal")
    report = TRACE["check"](base, trace, seal=seal)
    exe = binary_path(exe)
    stl = binary_path(stl) if stl is not None else None
    names = ["lab", "qsa", "replay"]
    binary = sha(exe.read_bytes())
    checks = {}
    count = 0
    stl_sha = sha(stl.read_bytes()) if stl else None
    for mode in TRACE["PRECISIONS"]:
        raw = read(trace / (mode + ".npz"), 32 << 20)
        need(sha(raw) == report["files"][mode]["sha256"], "attachment changed")
        f = TRACE["load_capture"](raw)
        scores = f["scores"]
        for layout in ("window", "prefix"):
            records = []
            for i, (_, n, end) in enumerate(TRACE["expected"]()):
                vis = n // 4
                width = TRACE["width"](end) if layout == "window" else vis
                for slot in range(2):
                    records.append(frame(vis, scores[i, slot, :width]))
            selection = f[layout]
            picks = [
                selection[i, j, : min(n // 4, 512)].astype("<u2").tobytes()
                for i, (_, n, _) in enumerate(TRACE["expected"]())
                for j in range(2)
            ]
            actual = child(exe, names, records, picks)
            if stl:
                need(child(stl, [], records, picks, True) == actual, "C++ probe mismatch")
            checks[mode + "-" + layout] = {"rows": len(picks), "digest": actual}
            count += len(picks)
    frames, want = map(list, zip(*synthetic(), strict=True))
    digest = child(exe, names, frames, want)
    if stl:
        need(child(stl, [], frames, want, True) == digest, "synthetic C++ mismatch")
    good = MARK + struct.pack("<I", 1) + frames[0]
    bad = [
        b"",
        good[:-1],
        good + b"x",
        MARK + struct.pack("<I", 5001),
        good[:12] + struct.pack("<II", 514, 513) + good[20:],
        good[:20] + struct.pack("<f", float("nan")) + good[24:],
        MARK + struct.pack("<I", 1) + frame(1, [0.0, 2.0]),
    ]
    for data in bad:
        child_run = subprocess.run(
            [exe, *names], input=data, capture_output=True, timeout=15, check=False
        )
        need(
            child_run.returncode == 2 and not child_run.stdout,
            "invalid input accepted or partially published",
        )
    need(
        binary == sha(exe.read_bytes()) and (not stl or stl_sha == sha(stl.read_bytes())),
        "changed executable",
    )
    data = {
        "schema": "lf-qsa-selector-replay-v1",
        "trace": seal,
        "exe": binary,
        "msvc_probe": stl_sha,
        "archived": count,
        "synthetic": len(want),
        "synthetic_digest": digest,
        "controls": len(bad),
        "checks": checks,
    }
    TRACE["write"](out, TRACE["encode"](data))
    print("PASS", count, len(want), len(bad), sha(TRACE["encode"](data)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("exe", "base", "trace", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("seal")
    ap.add_argument("--stl", type=Path)
    args = ap.parse_args()
    replay(args.exe, args.base, args.trace, args.seal, args.out, args.stl)
