"""Run or replay the fixed Y07 CPU normalization and embedding stations."""

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

C = runpy.run_path(str(Path(__file__).with_name("check_norm.py")))
PIN = "85e07ec9b243cb47d10378a4c5a35bd8cea27363f21f6fcfcc1a7741294b53c5"


def main(exe, base, out, action):
    folder = base / "v0111-norm-01/norm-reference"
    ref, _ = C["prepare"](folder, PIN)
    packet = C["packet"](ref)
    digest = C["sha"](exe)
    capture = out / "frame.bin"
    target = out / "report.json"
    if action == "run":
        out.mkdir()
        cmd = [exe, "lab", "y07", "norm"]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
        for bad in (packet[:-1], packet + b"x", bytes([packet[0] ^ 1]) + packet[1:]):
            proc = subprocess.run(cmd, input=bad, env=env, capture_output=True, check=False, timeout=20)
            if proc.returncode != 2 or proc.stdout or json.loads(proc.stderr)["argument"] != "stdin":
                raise ValueError("bad Y07 input accepted")
        raw = subprocess.run(
            cmd, input=packet, env=env, stdout=subprocess.PIPE, check=True, timeout=90
        ).stdout
        with capture.open("xb") as f:
            f.write(raw)
    elif action == "audit":
        raw = capture.read_bytes()
    else:
        raise ValueError("unknown action")
    if len(raw.splitlines()) != 1 or not raw.startswith(b"LFNORM1:"):
        raise ValueError("invalid Y07 capture")
    data = C["decode"](raw, C["expected_receipt"](ref))
    report = C["compare"](data, ref)
    if C["sha"](exe) != digest or C["sha"](folder / "reference.json") != PIN:
        raise ValueError("source changed")
    report.update(
        exe=digest,
        reference=PIN,
        frame=C["sha"](capture),
        receipt=data["receipt"],
        checker=C["sha"](Path(__file__)),
        status="PASS" if report["first"] is None else "FAIL",
    )
    if action == "run":
        with target.open("x", encoding="utf-8") as f:
            json.dump(report, f, allow_nan=False, sort_keys=True)
    elif json.loads(target.read_bytes()) != report:
        raise ValueError("norm report mismatch")
    print(
        report["status"],
        len(report["stations"]),
        len(report["controls"]),
        sum(x["calls"] for x in report["stations"].values()),
    )
    return int(report["status"] != "PASS")


if __name__ == "__main__":
    sys.exit(main(*map(Path, sys.argv[1:4]), sys.argv[4]))
