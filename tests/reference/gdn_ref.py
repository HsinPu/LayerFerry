"""Build the offline Y07 Tiny GDN oracle, before launching any Rust process."""

import argparse
import hashlib
import math
import runpy
from contextlib import ExitStack
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODEL = ROOT / "models/Tiny-Qwen4"
state = runpy.run_path(str(HERE / "check_state.py"))
weights = state["weights"]
W = runpy.run_path(str(HERE / "retention.py"))
LAYERS = (0, 1, 2, 4, 5, 6)
N = 39
IDS = [(17 * t + 42) % 8192 for t in range(N)]
CASES = [(kind, layer) for kind in ("upstream", "formula") for layer in LAYERS]
SCHEMA = "tiny-y07-gdn-v1"
# Fixed little-endian, unpadded FP32 frames. Pair numbers are exact integers.
SHAPES = {
    "x": (8,),
    "qkv": (512,),
    "features": (512,),
    "tail": (3, 512),
    "alpha": (8,),
    "b": (8,),
    "z": (8, 32),
    "rate": (8,),
    "decay": (8,),
    "beta": (8,),
    "pair": (8,),
    "q": (8, 32),
    "k": (8, 32),
    "v": (8, 32),
    "read": (8, 32),
    "delta": (8, 32),
    "memory": (8, 32, 32),
    "y": (8, 32),
    "norm": (8, 32),
    "gate": (8, 32),
    "gated": (8, 32),
    "output": (8,),
}
FRAME = np.dtype([(k, "<f4", shape) for k, shape in SHAPES.items()])


def formula():
    i = np.arange(N * 8).reshape(N, 8)
    return (((37 * i + 11) % 127 - 63) / 64).astype("<f4")


def decay(p, alpha):
    # Independent stable softplus; no reuse of the candidate's exponentiated A.
    u = alpha + p["dt_bias"]
    return np.exp(-np.exp(p["A_log"]) * np.logaddexp(np.float32(0), u))


def stations(p, x):
    if x.dtype != np.dtype("<f4") or x.shape != (N, 8) or not np.isfinite(x).all():
        raise ValueError("GDN input shape or dtype")
    result = np.empty(N, dtype=FRAME)
    raw = np.zeros((N + 3, 512), np.float32)
    memory = np.zeros((8, 32, 32), np.float32)
    for t, row in enumerate(result):
        row["x"] = x[t]
        for key, name in (("qkv", "qkv"), ("alpha", "a"), ("b", "b"), ("z", "z")):
            row[key] = (p[f"in_proj_{name}.weight"] @ x[t]).reshape(SHAPES[key])
        raw[t + 3] = row["qkv"]
        window = raw[t : t + 4]
        conv = (p["conv1d.weight"][:, 0, :] * window.T).sum(axis=1)
        row["features"] = conv / (1 + np.exp(-conv))
        row["tail"] = window[1:]
        row["rate"] = -np.exp(p["A_log"])
        row["decay"] = decay(p, row["alpha"])
        row["beta"] = 1 / (1 + np.exp(-row["b"]))
        row["pair"] = np.repeat(np.arange(4), 2)
        for name, part in (("q", row["features"][:128]), ("k", row["features"][128:256])):
            heads = part.reshape(4, 32)
            unit = heads / np.sqrt(np.sum(heads**2, axis=1, keepdims=True) + 1e-6)
            row[name] = np.repeat(unit, 2, axis=0)
        row["q"] /= np.sqrt(np.float32(32))
        row["v"] = row["features"][256:].reshape(8, 32)
        prior = row["decay"][:, None, None] * memory
        row["read"] = np.einsum("hi,hij->hj", row["k"], prior)
        row["delta"] = (row["v"] - row["read"]) * row["beta"][:, None]
        memory = prior + np.einsum("hi,hj->hij", row["k"], row["delta"])
        row["memory"] = memory
        y = np.einsum("hi,hij->hj", row["q"], memory)
        row["y"] = y
        row["norm"] = y / np.sqrt(np.mean(y * y, axis=1, keepdims=True) + 1e-6) * p["norm.weight"]
        row["gate"] = 1 / (1 + np.exp(-row["z"]))
        row["gated"] = row["norm"] * row["gate"]
        row["output"] = p["out_proj.weight"] @ row["gated"].ravel()
    if (
        not np.isfinite(result.view("<f4")).all()
        or np.any(result["rate"] >= 0)
        or np.any((result["decay"] < 0) | (result["decay"] > 1))
    ):
        raise ValueError("GDN reference numeric failure")
    return result


def agreement(got, ref, key):
    if got.shape != ref.shape or not np.isfinite(got).all() or not np.isfinite(ref).all():
        raise ValueError(f"{key}: shape or nonfinite")
    diff = np.abs(got.astype(np.float64) - ref.astype(np.float64))
    if np.any(diff > 1e-5 + 1e-5 * np.abs(ref.astype(np.float64))):
        raise ValueError(f"{key}: reference mismatch, max={diff.max()}")
    return float(diff.max())


def check64(params, rows):
    """Separate head loop, nonzero carried state, float64 scalar gates and matrix products."""
    p = {key: a.astype(np.float64) for key, a in params.items()}
    history = np.zeros((4, 512))
    memory = np.zeros((8, 32, 32))
    peak = 0.0
    for t, r in enumerate(rows[:10]):
        x = r["x"].astype(np.float64)
        history = np.roll(history, -1, axis=0)
        history[-1] = p["in_proj_qkv.weight"] @ x
        c = sum(history[j] * p["conv1d.weight"][:, 0, j] for j in range(4))
        f = (c / (1 + np.exp(-c))).reshape(-1, 32)
        vectors = np.empty((8, 32))
        for h in range(8):
            j = h // 2
            q = f[j] / math.sqrt(32 * (float(f[j] @ f[j]) + 1e-6))
            k = f[4 + j] / math.sqrt(float(f[4 + j] @ f[4 + j]) + 1e-6)
            u = float(p["in_proj_a.weight"][h] @ x + p["dt_bias"][h])
            d = math.exp(-math.exp(float(p["A_log"][h])) * (max(0, u) + math.log1p(math.exp(-abs(u)))))
            beta = 1 / (1 + math.exp(-float(p["in_proj_b.weight"][h] @ x)))
            s = memory[h] * d
            memory[h] = s + np.outer(k, beta * (f[8 + h] - s.T @ k))
            y = memory[h].T @ q
            z = p["in_proj_z.weight"][32 * h : 32 * (h + 1)] @ x
            vectors[h] = p["norm.weight"] * y / math.sqrt(float(y @ y) / 32 + 1e-6) / (1 + np.exp(-z))
        output = p["out_proj.weight"] @ vectors.ravel()
        for key, value in (
            ("features", f.ravel()),
            ("tail", history[1:]),
            ("memory", memory),
            ("gated", vectors),
            ("output", output),
        ):
            peak = max(peak, agreement(value, r[key], f"fp64 row {t} {key}"))
    return peak


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    return {s: sha(HERE / s) for s in ("gdn_ref.py", "check_state.py", "generate.py", "retention.py")}


def seal_case(p, x, expected):
    rows = stations(p, x)
    meta = {"fp64_max": check64(p, rows), "underflows": int(np.count_nonzero(rows["decay"] == 0))}
    if expected is not None:
        meta["upstream_max"] = agreement(rows["output"], expected, "upstream output")
    return meta, rows.tobytes()


def upstream(g):
    # The complete 39-token prefix is evaluated cold. No Rust inputs or cache feed the oracle.
    t = g["torch"]
    model = g["load"](MODEL)
    captured = {}

    def hook(i):
        def save(module, inputs, output):
            if i in captured:
                raise ValueError("repeated GDN hook")
            values = output[0] if isinstance(output, tuple) else output
            captured[i] = (inputs[0][0].numpy().copy(), values[0].numpy().copy())

        return save

    with t.inference_mode(), ExitStack() as stack:
        for layer in LAYERS:
            op = model.model.language_model.layers[layer].linear_attn
            stack.callback(op.register_forward_hook(hook(layer)).remove)
        ids = t.tensor([IDS], dtype=t.int64)
        result = model(
            input_ids=ids, attention_mask=t.ones_like(ids), use_cache=False, logits_to_keep=1
        )
        if (
            result.cache is not None
            or not t.isfinite(result.logits).all()
            or set(captured) != set(LAYERS)
        ):
            raise ValueError("incomplete cold GDN reference")
    return captured


def schema():
    return {
        "schema": SCHEMA,
        "ids": IDS,
        "layers": list(LAYERS),
        "names": list(SHAPES),
        "shapes": {k: list(v) for k, v in SHAPES.items()},
        "dtype": "<f4",
        "frame_bytes": FRAME.itemsize,
        "sources": sources(),
        "threads": 1,
        "atol": 1e-5,
        "rtol": 1e-5,
    }


def freeze(out):
    writer = W["Writer"](out, "long")
    info = schema()
    g = runpy.run_path(str(HERE / "generate.py"))
    observed = upstream(g)
    params = weights()
    cases = {}
    for kind, i in CASES:
        label = f"{kind}-{i}"
        x, y = observed[i] if kind == "upstream" else (formula(), None)
        cases[label], data = seal_case(params[i], x, y)
        writer.publish(label + ".f32", data, N * FRAME.itemsize)
        if y is not None:
            writer.publish(label + "-hf.f32", y.astype("<f4").tobytes(), N * 8 * 4)
    if schema() != info or any(sha(MODEL / k) != d for k, d in g["EXPECTED"].items()):
        raise ValueError("reference dependency changed")
    info.update(
        cases=cases,
        files=g["EXPECTED"],
        modeling=g["MODELING"],
        artifacts=dict(writer.files),
        versions={k: g[k].__version__ for k in ("torch", "transformers", "safetensors")}
        | {"numpy": np.__version__},
    )
    writer.publish("reference.json", W["encode"](info), 256 << 10, terminal=True)
    return sha(writer.out / "reference.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    print(freeze(ap.parse_args().out))
