"""Independent frozen inputs and results for Tiny GPU boundary operators."""

import hashlib
import json
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PINS = [
    "4802c7dd1845018940ee6e54d28e0fd6e106182b4491e9d1b0ed082bf70a40ea",
    "da2da044134e8947d07ad1e3ff9da338633e76a9e3e12464058ddc2eedbb6c6f",
    "987e9acd7c4c511f5dfe0733bf1a26013e23e4a53792d8c24cabde764a0de962",
]
DIRS = ["v0113-hc-01/hc-ref", "v0115-ple-01/ple-ref", "v0116-head-01/head-ref"]
VERSION = "0.2.8-dev.48.4"
VOCAB = 248320


def sha(b):
    return hashlib.sha256(b).hexdigest()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def freeze(base):
    metas = []
    files = []
    for name, pin in zip(DIRS, PINS, strict=True):
        root = base / name
        raw = (root / "reference.json").read_bytes()
        require(sha(raw) == pin, "changed reference")
        meta = json.loads(raw)
        items = {}
        for k, v in meta["artifacts"].items():
            data = (root / k).read_bytes()
            require(sha(data) == v["sha256"], "changed " + k)
            items[k] = data
        metas.append(meta)
        files.append(items)
    tensor, table, embedding = runpy.run_path(str(HERE / "check_ple_hc.py"))["load"]()
    raw = (HERE.parents[1] / "models/Tiny-Qwen4/model.safetensors").read_bytes()
    require(sha(raw) == metas[0]["files"]["model.safetensors"], "wrong model")
    start = 8 + int.from_bytes(raw[:8], "little")
    info = json.loads(raw[8:start])
    lo, hi = info["lm_head.weight"]["data_offsets"]
    ids = metas[1]["ids"]
    cases = json.loads(files[0]["cases.json"])
    rows = json.loads(files[1]["rows.json"])
    ple = rows["upstream"] + rows["formula"]
    payload = bytearray()

    def put(a, dtype="<f4"):
        payload.extend(np.asarray(a, dtype=dtype).tobytes())

    for k in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"):
        put(tensor("layers.1.ple.ple_embedding." + k), "<i8")
    put(ids, "<u4")
    put(tensor("embed_tokens.weight", True), "<u2")
    payload.extend(raw[start + lo : start + hi])
    put(table, "<u2")
    for site in metas[0]["sites"]:
        for k in ["hc_norm", "input_mix_weight_down", "input_mix_weight_up", "block_inject_weight"]:
            put(
                np.zeros(128)
                if k == "block_inject_weight" and site == "hyper_connection_mixer"
                else tensor(site + "." + k + ".weight")
            )
    for i, c in enumerate(cases):
        require((c["site"], c["row"]) == divmod(i, 9), "order")
        put(c["x"])
        put(c["y"] if c["y"] is not None else np.zeros(8))
    for k in ["key_proj", "value_proj", "norm_key", "norm_query", "norm_conv", "conv1d"]:
        put(tensor("layers.1.ple." + k + ".weight"))
    for r in ple:
        put(r["x"])
    payload.extend(files[2]["x.f32"])
    target = {"embed": np.tile(embedding[ids], (1, 4))}
    for k, n in [("mixed", 8), ("gate", 4), ("residual", 32)]:
        target[k] = np.array([r["fields"].get(k, [0] * n) for r in cases])
    for k in ("window", "rows", "bits", "gates", "input", "history", "output"):
        target[k] = np.array([r["fields"][k] for r in ple])
    target["hidden"] = np.frombuffer(files[2]["hidden.f32"], "<f4").reshape(9, 8)
    target["logits"] = np.frombuffer(files[2]["logits.f32"], "<f4").reshape(9, VOCAB)
    require(np.array_equal(target["logits"].argmax(axis=1), metas[2]["argmax"]), "oracle argmax")
    return payload, target


def compare(name, a, b):
    require(
        a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), name + " shape/nonfinite"
    )
    d = np.abs(a.astype("f8") - b.astype("f8"))
    bad = d > (
        0 if name in ("embed", "window", "rows", "bits") else 1e-5 + 1e-5 * np.abs(b.astype("f8"))
    )
    if bad.any():
        raise ValueError(
            f"{name} first {np.unravel_index(np.flatnonzero(bad)[0], b.shape)} max {d.max()}"
        )
    if name == "logits":
        require(a.ndim == 2 and a.shape[1] == VOCAB, "partial vocabulary")
        require(np.array_equal(a.argmax(axis=1), b.argmax(axis=1)), "argmax")
    return float(d.max())


def main(exe, base, out):
    require(
        out.is_absolute() and not out.resolve().is_relative_to(HERE.parents[1]),
        "external evidence only",
    )
    out.mkdir()
    packet, expected = freeze(base)
    pin = sha(exe.read_bytes())
    size = sum(v.size * 4 for v in expected.values())
    inventory = json.loads(subprocess.check_output([exe, "list"], timeout=30))
    ids = [d["id"] for d in inventory["devices"] if d["cc"] == [7, 5]]
    require(len(set(ids)) == len(ids) == 2, "expected two cards")
    reports = []
    first = None
    for gpu in ids:
        for chunk in (1, 10):
            p = subprocess.run(
                [exe, "edges", gpu], input=bytes([chunk]) + packet, capture_output=True, timeout=90
            )
            require(p.returncode == 0, p.stderr.decode(errors="replace"))
            require(len(p.stdout) > size, "incomplete trace")
            row = json.loads(p.stdout[size:])
            r = row["result"]
            require(
                row["action"] == "edges"
                and row["version"] == VERSION
                and row["device"] == gpu
                and row["context_released"] is True
                and r["chunk"] == chunk,
                "identity",
            )
            peaks = {}
            offset = 0
            for k, v in expected.items():
                a = np.frombuffer(p.stdout, dtype="<f4", count=v.size, offset=offset).reshape(v.shape)
                peaks[k] = compare(k, a, v)
                offset += v.size * 4
            require(np.array_equal(r["argmax"], expected["logits"].argmax(axis=1)), "device argmax")
            digest = sha(p.stdout[:size])
            first = first or digest
            require(first == digest == r["trace"], "changed output")
            reports.append({"receipt": row, "peaks": peaks})
            print("PASS", gpu, chunk, peaks, flush=True)
    good = bytes([1]) + packet
    for bad in [good[:-1], good + b"X", bytes([0]) + packet, good[:-1] + bytes([good[-1] ^ 1])]:
        p = subprocess.run([exe, "edges", ids[0]], input=bad, capture_output=True, timeout=60)
        require(
            p.returncode == 4 and not p.stdout and b"edge input" in p.stderr, "invalid packet accepted"
        )
    require(pin == sha(exe.read_bytes()), "changed exe")
    with (out / "report.json").open("x") as f:
        json.dump(
            {
                "exe": pin,
                "inventory": inventory,
                "reports": reports,
                "references": PINS,
                "invalid": 4,
                "input": sha(packet),
            },
            f,
            indent=2,
            allow_nan=False,
        )
    print("PASS", len(reports), sha((out / "report.json").read_bytes()))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))