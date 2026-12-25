"""Frozen Tiny QSA station comparison; no candidate outputs feed the oracle."""

import hashlib
import json
import runpy
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
H = runpy.run_path(str(HERE / "qsa_ref.py"))
KEYS = [
    "k_proj.weight",
    "v_proj.weight",
    "k_norm.weight",
    "indexer.index_qk_proj.weight",
    "indexer.q_layernorm.weight",
    "indexer.k_layernorm.weight",
    "q_proj.weight",
    "q_norm.weight",
    "o_proj.weight",
]
POINTS = [
    1,
    3,
    4,
    5,
    255,
    256,
    257,
    511,
    512,
    513,
    2047,
    2048,
    2049,
    2050,
    2051,
    2052,
    2053,
    2054,
    2055,
    2056,
    4096,
    4224,
]
FRAME = [
    ("index_q", 512),
    ("scores", 1056),
    ("rows", 2051),
    ("q", 1024),
    ("gate", 1024),
    ("prob", 16 * 2051),
    ("attended", 1024),
    ("gated", 1024),
    ("output", 8),
]
CACHE = [("keys", 4224 * 128), ("values", 4224 * 128), ("raw", 4224 * 128), ("groups", 1056 * 128)]


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check(name, got, ref):
    ref = ref.ravel()
    require(
        got.size >= ref.size and np.isfinite(got).all() and np.isfinite(ref).all(),
        name + " missing or nonfinite",
    )
    require(not got[ref.size :].any(), name + " wrote padding")
    delta = np.abs(got[: ref.size].astype("f8") - ref.astype("f8"))
    bad = delta > (0 if name.endswith("rows") else 1e-5 + 1e-5 * np.abs(ref.astype("f8")))
    if bad.any():
        i = int(np.flatnonzero(bad)[0])
        raise ValueError(f"{name} index {i}: {got[i]} vs {ref[i]}, max {delta.max()}")
    return float(delta.max(initial=0))


def causal(n, rows):
    full = min(n // 4, 512) * 4
    require(
        rows.shape == (full + n % 4,) and np.all(np.isfinite(rows)) and np.all(rows == np.floor(rows)),
        "row layout",
    )
    require(np.all((rows >= 0) & (rows < n)) and np.all(rows[1:] > rows[:-1]), "noncausal rows")
    groups = rows[:full].reshape(-1, 4)
    require(
        np.all(groups[:, 0] % 4 == 0) and np.all(groups == groups[:, :1] + np.arange(4)),
        "partial group selected",
    )
    require(np.array_equal(rows[full:], np.arange(n - n % 4, n)), "missing tail")


def compare(data, ref, cache):
    cursor = 0
    peaks = {}
    for n, fields, expected in [*((n, FRAME, ref[n]) for n in POINTS), (4224, CACHE, cache)]:
        for key, size in fields:
            v = check(f"{n} {key}", data[cursor : cursor + size], expected[key])
            if key == "rows":
                causal(n, data[cursor : cursor + expected[key].size])
            peaks[key] = max(peaks.get(key, 0), v)
            cursor += size
    require(cursor == len(data), "trace length")
    return peaks


def main(exe, out):
    require(
        out.is_absolute() and not out.resolve().is_relative_to(HERE.parents[1]),
        "external evidence only",
    )
    out.mkdir()
    pin = sha(exe.read_bytes())
    params = H["S"]["weights"]()
    inventory = json.loads(subprocess.check_output([exe, "list"], timeout=30))
    ids = [d["id"] for d in inventory["devices"] if d["cc"] == [7, 5]]
    require(len(set(ids)) == len(ids) == 2, "expected two cards")
    results = []
    size = 4 * (len(POINTS) * sum(k for _, k in FRAME) + sum(k for _, k in CACHE))
    for layer in [3, 7]:
        p = params[layer]
        cache = {}
        ref = H["stations"](p, H["formula"](4224), POINTS, history=cache)
        weights = b"".join(p[k].tobytes() for k in KEYS)
        refpin = sha(
            b"".join(ref[n][k].tobytes() for n in POINTS for k, _ in FRAME)
            + b"".join(cache[k].tobytes() for k, _ in CACHE)
        )
        first = None
        for gpu in ids:
            for chunk in (17, 512):
                packet = struct.pack("<II", layer, chunk) + weights
                proc = subprocess.run([exe, "qsa", gpu], input=packet, capture_output=True, timeout=120)
                require(proc.returncode == 0, proc.stderr.decode(errors="replace"))
                require(len(proc.stdout) > size, "incomplete trace")
                receipt = json.loads(proc.stdout[size:])
                info = receipt["result"]
                require(
                    receipt["version"] == "0.2.8-dev.48.4"
                    and receipt["context_released"] is True
                    and receipt["device"] == gpu
                    and receipt["action"] == "qsa",
                    "wrong process",
                )
                require(
                    info["layer"] == layer
                    and info["chunk"] == chunk
                    and info["points"] == POINTS
                    and info["controls"] == 3,
                    "wrong schedule",
                )
                peaks = compare(np.frombuffer(proc.stdout, dtype="<f4", count=size // 4), ref, cache)
                digest = sha(proc.stdout[:size])
                first = first or digest
                require(first == digest == info["trace"], "cut or card changed trace")
                results.append({"receipt": receipt, "peaks": peaks, "reference": refpin})
                print("PASS", layer, gpu, chunk, max(peaks.values()), flush=True)
    for bad in (
        packet[:-1],
        packet + b"X",
        packet[:-1] + bytes([packet[-1] ^ 1]),
        struct.pack("<II", 7, 0) + weights,
    ):
        proc = subprocess.run([exe, "qsa", ids[0]], input=bad, capture_output=True, timeout=30)
        require(
            proc.returncode == 4 and not proc.stdout and b"QSA input" in proc.stderr,
            "invalid packet accepted",
        )
    require(sha(exe.read_bytes()) == pin, "binary changed")
    with (out / "report.json").open("x") as f:
        json.dump(
            {
                "exe": pin,
                "inventory": inventory,
                "reports": results,
                "invalid": 4,
                "oracle": sha((HERE / "qsa_ref.py").read_bytes()),
            },
            f,
            indent=2,
            allow_nan=False,
        )
    print("PASS", len(results), sha((out / "report.json").read_bytes()))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))