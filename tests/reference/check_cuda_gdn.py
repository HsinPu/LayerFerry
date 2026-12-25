"""Independent Y07 station oracle for the isolated Tiny CUDA recurrence."""

import hashlib
import json
import runpy
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
H = runpy.run_path(str(HERE / "gdn_ref.py"))
KEYS = [
    "in_proj_qkv.weight",
    "in_proj_a.weight",
    "in_proj_b.weight",
    "in_proj_z.weight",
    "conv1d.weight",
    "A_log",
    "dt_bias",
    "norm.weight",
    "out_proj.weight",
]


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def reference(p, n):
    # Extend only the formula length, leaving the pinned CPU oracle source unchanged.
    scope = runpy.run_path(str(HERE / "gdn_ref.py"))
    scope["stations"].__globals__["N"] = n
    x = scope["formula"]()
    y = scope["stations"](p, x)
    return y, scope["check64"](p, y)


def compare(got, ref):
    require(got.shape == ref.shape and got.dtype == ref.dtype and len(got) > 0, "bad trace layout")
    peaks = dict.fromkeys(H["SHAPES"], 0.0)
    for i in range(0, len(ref), 128):
        first = None
        for field, key in enumerate(H["SHAPES"]):
            a = got[key][i : i + 128]
            b = ref[key][i : i + 128]
            try:
                if key in ("x", "pair"):
                    require(np.array_equal(a, b), key)
                peaks[key] = max(peaks[key], H["agreement"](a, b, key))
            except ValueError:
                limit = 0 if key in ("x", "pair") else 1e-5 + 1e-5 * np.abs(b.astype(np.float64))
                bad = ~np.isfinite(a) | ~np.isfinite(b) | (np.abs(a.astype(np.float64) - b) > limit)
                index = tuple(int(x) for x in np.unravel_index(np.flatnonzero(bad)[0], bad.shape))
                point = (i + index[0], field, index[1:], key)
                if first is None or point < first:
                    first = point
        if first is not None:
            row, _, index, key = first
            raise ValueError(f"{key} row {row} index {index}")
    return peaks


def main(exe, out):
    require(
        out.is_absolute() and not out.resolve().is_relative_to(HERE.parents[1]),
        "external evidence only",
    )
    out.mkdir()
    pin = sha(exe.read_bytes())
    params = H["weights"]()
    frame = H["FRAME"]
    require(frame.itemsize == 13376 * 4, "frame changed")
    inventory = json.loads(subprocess.check_output([exe, "list"], timeout=30))
    ids = [d["id"] for d in inventory["devices"] if d["cc"] == [7, 5]]
    require(len(set(ids)) == len(ids) == 2, "expected two cards")
    results = []
    for layer in [1, 2, 4, 5, 6, 0]:
        n = 4224 if layer == 0 else 39
        ref, fp64 = reference(params[layer], n)
        weights = b"".join(params[layer][k].tobytes() for k in KEYS)
        frozen = sha(ref.tobytes())
        first = None
        for gpu in ids:
            for chunk in (128, 17):
                packet = struct.pack("<III", layer, n, chunk) + weights
                p = subprocess.run([exe, "gdn", gpu], input=packet, capture_output=True, timeout=180)
                require(p.returncode == 0, p.stderr.decode(errors="replace"))
                size = n * frame.itemsize
                require(len(p.stdout) > size, "missing receipt")
                receipt = json.loads(p.stdout[size:])
                info = receipt["result"]
                require(
                    receipt["device"] == gpu
                    and receipt["version"] == "0.2.8-dev.48.4"
                    and receipt["context_released"] is True
                    and receipt["action"] == "gdn",
                    "identity",
                )
                require(
                    [info[k] for k in ("layer", "rows", "chunk", "launches")]
                    == [layer, n, chunk, (n + chunk - 1) // chunk],
                    "wrong schedule",
                )
                got = np.frombuffer(p.stdout, dtype=frame, count=n)
                peaks = compare(got, ref)
                digest = sha(memoryview(p.stdout)[:size])
                first = first or digest
                require(first == digest == info["trace"], "state changed across cuts or cards")
                results.append({"receipt": receipt, "reference": frozen, "fp64": fp64, "peaks": peaks})
                del got, p
        print("PASS", layer, n, max(peaks.values()), flush=True)
        del ref
    for bad_packet in (
        packet[:-1],
        packet + b"X",
        packet[:-1] + bytes([packet[-1] ^ 1]),
        struct.pack("<III", 0, 4224, 0) + weights,
    ):
        p = subprocess.run([exe, "gdn", ids[0]], input=bad_packet, capture_output=True, timeout=30)
        require(
            p.returncode == 4 and not p.stdout and b"GDN input" in p.stderr, "invalid packet accepted"
        )
    require(sha(exe.read_bytes()) == pin, "binary changed")
    with (out / "report.json").open("x") as f:
        json.dump(
            {
                "exe": pin,
                "inventory": inventory,
                "reports": results,
                "invalid": 4,
                "oracle": sha((HERE / "gdn_ref.py").read_bytes()),
            },
            f,
            indent=2,
            allow_nan=False,
        )
    print("PASS", len(results), sha((out / "report.json").read_bytes()))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))