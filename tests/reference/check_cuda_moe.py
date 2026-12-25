"""Independent FP32/FP64 MoE lab validator; the oracle never reads candidate fields."""

import hashlib
import json
import runpy
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
H = runpy.run_path(str(HERE / "moe_ref.py"))
PIN = "21648b1fe48f98e5c866c6c89b05626028aa3fe5b7e93fe8d373c6360f3e8e63"
KEYS = [
    "gate.weight",
    "experts.gate_up_proj",
    "experts.down_proj",
    "shared_expert.gate_proj.weight",
    "shared_expert.up_proj.weight",
    "shared_expert.down_proj.weight",
    "shared_expert_gate.weight",
]
FRAME = np.dtype([(k, "<f4", v) for k, v in H["SHAPES"].items()])


def sha(b):
    return hashlib.sha256(b).hexdigest()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def compare(key, a, b):
    a, b = np.asarray(a, dtype="f8"), np.asarray(b, dtype="f8")
    require(
        a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(),
        key + " shape or nonfinite",
    )
    d = np.abs(a - b)
    bad = d > (0 if key == "top" else 1e-5 + 1e-5 * np.abs(b))
    if bad.any():
        i = np.unravel_index(np.flatnonzero(bad)[0], d.shape)
        raise ValueError(f"{key} {i}: {a[i]} vs {b[i]}")
    return float(d.max())


def validate(got, expected):
    require(got.shape == expected.shape == (73,) and got.dtype == FRAME, "trace size")
    peaks = {k: compare(k, got[k], expected[k]) for k in H["SHAPES"]}
    require(set(got["top"][:, :8].ravel()) == set(range(32)), "coverage")
    require(np.all(np.abs(got["weights"].sum(axis=1) - 1) < 1e-6), "normalization")
    require(np.array_equal(got["top"][-1], np.arange(9)), "tie")
    # Internal arithmetic identities are checked separately from oracle error.
    require(np.array_equal(got["shared"], got["down"][:, 8] * got["scale"]), "shared scale")
    routed = np.add.accumulate(got["weights"][:, :, None] * got["down"][:, :8], axis=1)[:, -1]
    require(np.array_equal(got["routed"], routed), "routed sum")
    require(np.array_equal(got["output"], got["routed"] + got["shared"]), "merge once")
    return peaks


def freeze(params, layer, cases):
    rows = [r for r in cases if r["layer"] == layer]
    require([r["row"] for r in rows] == list(range(8)), "frozen row order")
    g = params["gate.weight"]
    x = np.vstack(
        (np.array([r["x"] for r in rows], dtype="<f4"), 16 * g, -16 * g, np.zeros((1, 8), "<f4"))
    )
    frames = np.empty(len(x), dtype=FRAME)
    wide = 0.0
    for i, row in enumerate(x):
        f = H["formula"](params, row)
        f64 = H["formula"](params, row, np.float64, f["top"])
        for k in H["SHAPES"]:
            if i < 8:
                compare(k, f[k], rows[i]["fields"][k])
            wide = max(wide, compare(k, f[k], f64[k]))
            frames[k][i] = f[k]
    validate(frames, frames)
    return b"".join(params[k].tobytes() for k in KEYS) + x.tobytes(), frames, wide


def main(exe, ref, out):
    require(
        out.is_absolute() and not out.resolve().is_relative_to(HERE.parents[1]), "external evidence"
    )
    out.mkdir()
    pin = sha(exe.read_bytes())
    raw = (ref / "reference.json").read_bytes()
    require(sha(raw) == PIN, "wrong reference")
    data = (ref / "cases.json").read_bytes()
    require(sha(data) == json.loads(raw)["artifacts"]["cases.json"]["sha256"], "damaged cases")
    params = runpy.run_path(str(HERE / "check_moe.py"))["load"](H["N"]["MODEL"])
    cases = json.loads(data)
    frozen = [freeze(p, i, cases) for i, p in enumerate(params)]
    inventory = json.loads(subprocess.check_output([exe, "list"], timeout=30))
    ids = [d["id"] for d in inventory["devices"] if d["cc"] == [7, 5]]
    require(len(set(ids)) == len(ids) == 2, "two cards required")
    results = []
    size = 73 * FRAME.itemsize
    for layer, (payload, expected, wide) in enumerate(frozen):
        first = None
        for gpu in ids:
            for chunk in (7, 73):
                packet = struct.pack("<II", layer, chunk) + payload
                p = subprocess.run([exe, "moe", gpu], input=packet, capture_output=True, timeout=90)
                require(p.returncode == 0, p.stderr.decode(errors="replace"))
                require(len(p.stdout) > size, "incomplete")
                receipt = json.loads(p.stdout[size:])
                info = receipt["result"]
                require(
                    receipt["device"] == gpu
                    and receipt["version"] == "0.2.8-dev.48.4"
                    and receipt["action"] == "moe"
                    and receipt["context_released"] is True,
                    "identity",
                )
                require(
                    [info[k] for k in ("layer", "chunk", "rows", "controls")] == [layer, chunk, 73, 3],
                    "schedule",
                )
                got = np.frombuffer(p.stdout, dtype=FRAME, count=73)
                peaks = validate(got, expected)
                digest = sha(p.stdout[:size])
                first = first or digest
                require(first == digest == info["trace"], "trace differs")
                results.append(
                    {
                        "receipt": receipt,
                        "peaks": peaks,
                        "fp64": wide,
                        "reference": sha(expected.tobytes()),
                    }
                )
        print("PASS", layer, flush=True)
    for bad in (
        packet[:-1],
        packet + b"X",
        packet[:-1] + bytes([packet[-1] ^ 1]),
        struct.pack("<II", 0, 73) + payload,
        struct.pack("<II", 7, 0) + payload,
    ):
        p = subprocess.run([exe, "moe", ids[0]], input=bad, capture_output=True, timeout=30)
        require(
            p.returncode == 4 and not p.stdout and b"MoE input" in p.stderr, "invalid packet accepted"
        )
    require(pin == sha(exe.read_bytes()), "exe changed")
    with (out / "report.json").open("x") as f:
        json.dump(
            {
                "exe": pin,
                "inventory": inventory,
                "reports": results,
                "invalid": 5,
                "prior": PIN,
                "oracle": sha((HERE / "moe_ref.py").read_bytes()),
            },
            f,
            indent=2,
            allow_nan=False,
        )
    print("PASS", len(results), sha((out / "report.json").read_bytes()))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))