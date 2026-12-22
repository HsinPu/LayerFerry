"""Y07 Tiny QSA: upstream hidden inputs and independent, pre-candidate FP32 stations."""

import argparse
import hashlib
import io
import runpy
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
MODEL = HERE.parents[1] / "models/Tiny-Qwen4"
LAYERS = (3, 7)
POINTS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 255, 256, 257, 511, 512, 513, *range(2047, 2054))
N = POINTS[-1]
CASES = tuple((kind, i) for kind in ("upstream", "formula") for i in LAYERS)
S = runpy.run_path(str(HERE / "check_state.py"))


def select(scores, n):
    if n <= 0 or scores.ndim != 1 or len(scores) < n // 4 or not np.isfinite(scores[: n // 4]).all():
        raise ValueError("invalid visible index score")
    ranked = np.argsort(-scores[: n // 4], kind="stable")[:512]
    mask = np.zeros(n, dtype=bool)
    mask[: n // 4 * 4].reshape(-1, 4)[ranked] = True
    mask[n // 4 * 4 :] = True
    return np.flatnonzero(mask)


def formula(length):
    i = np.arange(length * 8, dtype=np.int64)
    return (((37 * i + 11) % 127 - 63) / 64).astype("<f4").reshape(length, 8)


def rotate(x, axes):
    # Explicit section map, independent of the candidate's implementation.
    p = np.asarray(axes, dtype="<f4")[:, [0, 1, 2, 0, 1, 2, 0, 1]]
    omega = (10_000_000.0 ** (np.arange(8) / 8)).astype("<f4")
    phase = (p * (np.float32(1) / omega)).reshape(len(x), *([1] * (x.ndim - 2)), 8)
    out = x.copy()
    a, b = x[..., :8], x[..., 8:16]
    out[..., :8] = a * np.cos(phase) - b * np.sin(phase)
    out[..., 8:16] = a * np.sin(phase) + b * np.cos(phase)
    return out


def linear(x, w):
    # [tokens,8] @ [8,out]. Preserve FP32 rounding without a BLAS-dependent reduction.
    y = np.zeros((len(x), len(w)), dtype=np.float32)
    for lhs, rhs in zip(x.T, w.T, strict=True):
        y += np.outer(lhs, rhs)
    return y


def total(x):
    return np.add.accumulate(x, axis=-1)[..., -1]


def rms(x, w):
    scale = np.reciprocal(np.sqrt(total(x * x)[..., None] / np.float32(x.shape[-1]) + np.float32(1e-6)))
    return x * scale * (1 + w)


def stations(p, x, points=POINTS, *, history=None):
    if x.dtype != np.float32 or x.shape != (points[-1], 8) or not np.isfinite(x).all():
        raise ValueError("invalid input")
    pos = np.repeat(np.arange(len(x))[:, None], 3, axis=1)
    rows = np.asarray(points) - 1
    kv = linear(x, p["k_proj.weight"]).reshape(-1, 2, 64)
    norm_k = rms(kv, p["k_norm.weight"])
    key = rotate(norm_k, pos)
    value = linear(x, p["v_proj.weight"]).reshape(-1, 2, 64)
    iqk = linear(x, p["indexer.index_qk_proj.weight"])
    raw = iqk[:, 512:]
    iq_norm = rms(iqk[rows, :512].reshape(-1, 4, 128), p["indexer.q_layernorm.weight"])
    iq = rotate(iq_norm, pos[rows])
    stack = raw[: len(x) // 4 * 4].reshape(-1, 4, 128)
    means = np.add.accumulate(stack, axis=1)[:, -1] / np.float32(4)
    block_norm = rms(means, p["indexer.k_layernorm.weight"])
    blocks = rotate(block_norm, pos[3::4] - 3)
    if history is not None:
        history.update(keys=key.reshape(-1, 128), values=value.reshape(-1, 128), raw=raw, groups=blocks)
        if not all(np.isfinite(a).all() for a in history.values()):
            raise ValueError("nonfinite station history")
    raw_qg = linear(x[rows], p["q_proj.weight"]).reshape(-1, 16, 128)
    q_norm = rms(raw_qg[:, :, :64], p["q_norm.weight"])
    query = rotate(q_norm, pos[rows])
    result = {}
    for j, n in enumerate(points):
        a = n - 1
        b = n // 4
        scores = total(np.maximum(total(iq[j][None] * blocks[:b, None, :]), 0)) / np.sqrt(
            np.float32(128)
        )
        selected = select(scores, n)
        k = key[selected].transpose(1, 0, 2)
        q = query[j].reshape(2, 8, 64)
        logits = total(q[:, :, None, :] * k[:, None, :, :]).reshape(16, -1) / np.float32(8)
        prob = np.exp(logits - logits.max(axis=1, keepdims=True))
        prob /= total(prob)[:, None]
        v = value[selected].transpose(1, 0, 2)
        per_head = np.einsum("ghn,gnd->ghd", prob.reshape(2, 8, -1), v, optimize=False).reshape(16, 64)
        gate = raw_qg[j, :, 64:]
        gated = per_head / (1 + np.exp(-gate))
        output = total(p["o_proj.weight"] * gated.ravel())
        latest = slice(b - 1, b) if n % 4 == 0 else slice(0, 0)
        result[n] = {
            "input": x[a],
            "raw_k": kv[a],
            "norm_k": norm_k[a],
            "k": key[a],
            "v": value[a],
            "raw_index": iqk[a],
            "index_norm": iq_norm[j],
            "index_q": iq[j],
            "mean": means[latest],
            "block_norm": block_norm[latest],
            "block": blocks[latest],
            "positions": np.arange(4 * b, n, dtype="<i8"),
            "tail": raw[4 * b : n],
            "scores": scores,
            "rows": selected.astype("<i8"),
            "raw_qg": raw_qg[j],
            "q_norm": q_norm[j],
            "q": query[j],
            "gate": gate,
            "prob": prob,
            "attended": per_head,
            "gated": gated,
            "output": output,
        }
    return result


def small64(p, x):
    # Different formulation: complex phase, FP64 dense attention per head. No compressed selection here.
    if not 1 <= len(x) <= 10:
        raise ValueError("FP64 sanity check is for the short unpruned prefix")

    def projected(name):
        return x.astype("f8") @ p[name + ".weight"].astype("f8").T

    def rotated(v, name, t):
        y = (
            (1 + p[name + ".weight"].astype("f8"))
            * v
            / np.sqrt(np.mean(v**2, axis=-1, keepdims=True) + 1e-6)
        )
        pair = y[..., :8] + 1j * y[..., 8:16]
        pair *= np.exp(1j * t / np.power(1e7, np.arange(8) / 8))
        y[..., :8], y[..., 8:16] = pair.real, pair.imag
        return y

    n = len(x)
    raw = projected("q_proj")[-1].reshape(16, 2, 64)
    q = rotated(raw[:, 0], "q_norm", n - 1)
    k = rotated(projected("k_proj").reshape(n, 2, 64), "k_norm", np.arange(n)[:, None, None])
    v = projected("v_proj").reshape(n, 2, 64)
    iqk = projected("indexer.index_qk_proj")
    iq = rotated(iqk[-1, :512].reshape(4, 128), "indexer.q_layernorm", n - 1)
    scores = []
    for start in range(0, n - 3, 4):
        group = rotated(iqk[start : start + 4, 512:].mean(axis=0), "indexer.k_layernorm", start)
        scores.append(sum(max(row @ group, 0) for row in iq) / np.sqrt(128.0))
    prob = []
    attended = []
    for h, query in enumerate(q):
        logits = (k[:, h // 8] @ query) / 8
        a = np.exp(logits - logits.max())
        prob.append(a / a.sum())
        attended.append(prob[-1] @ v[:, h // 8])
    gated = np.array(attended) / (1 + np.exp(-raw[:, 1]))
    return {
        "q": q,
        "k": k[-1],
        "index_q": iq,
        "scores": np.array(scores),
        "prob": np.array(prob),
        "attended": np.array(attended),
        "gated": gated,
        "output": p["o_proj.weight"].astype("f8") @ gated.ravel(),
    }


def visible(rows, expected):
    if rows.shape != (len(rows), 2051) or rows.dtype.kind != "i" or (rows < -1).any():
        raise ValueError("invalid selection shape or padding")
    for n, row in enumerate(rows, 1):
        chosen = np.sort(row[row >= 0])
        want = np.arange(n) if n < 2052 else expected[n]["rows"]
        if not np.array_equal(chosen, want):
            raise ValueError(f"causal mask mismatch M={n}")
    return len(rows)


W = runpy.run_path(str(HERE / "retention.py"))
SOURCES = ("qsa_ref.py", "check_state.py", "generate.py", "retention.py")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sources():
    return {k: sha(HERE / k) for k in SOURCES}


def pack(row):
    buf = io.BytesIO()
    np.savez(buf, **row)
    return buf.getvalue()


def upstream(g):
    t, hf = g["torch"], g["hf"]
    model = g["load"](MODEL)
    data = {i: {} for i in LAYERS}
    top = hf.select_topk_indices

    def stable(scores, budget, **kw):
        return top(scores, budget, **dict(kw, deterministic=True))

    def save(io, slot):
        def record(module, x, y):
            if slot == "selection":
                io[slot] = y[0].cpu().numpy().copy()
            else:
                io["input"] = x[0][0].cpu().numpy().copy()
                io["output"] = y[0][0].cpu().numpy().copy()

        return record

    with t.inference_mode(), ExitStack() as stack:
        stack.enter_context(patch.object(hf, "select_topk_indices", stable))
        for i in LAYERS:
            att = model.model.language_model.layers[i].self_attn
            for op, slot in ((att.indexer, "selection"), (att, "attention")):
                stack.callback(op.register_forward_hook(save(data[i], slot)).remove)
        ids = (17 * t.arange(N, dtype=t.int64) + 42) % 8192
        result = model(
            input_ids=ids[None, :],
            attention_mask=t.ones((1, N), dtype=t.int64),
            use_cache=False,
            logits_to_keep=1,
        )
        if result.cache is not None or not t.isfinite(result.logits).all():
            raise ValueError("cold upstream")
        controls = []
        for last in (np.float32(1), np.nextafter(np.float32(1), np.float32(2))):
            x = t.ones((1, 1, 640), dtype=t.float32)
            x[..., 512] = float(last)
            x[..., 513:] = 1000
            for n in (2052, 2053):
                indices = hf.select_compression_indices(x, t.arange(n + 1)[None, :], 2048, 4)[
                    0, 0
                ].numpy()
                actual = np.sort(indices[indices >= 0])
                expected = select(x[0, 0].numpy(), n)
                if not np.array_equal(actual, expected):
                    raise ValueError("upstream tie cutoff")
                controls.append(
                    {
                        "n": n,
                        "last": float(last),
                        "omitted": min(set(range(n)) - set(actual.tolist())) // 4,
                        "tail": actual[2048:].tolist(),
                    }
                )
    return data, controls


def agreement(x, y, label):
    if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(f"invalid {label}")
    delta = np.abs(x.astype("f8") - y)
    bad = delta > 1e-5 + 1e-5 * np.abs(y.astype("f8"))
    if np.any(bad):
        raise ValueError(f"{label} at {np.argwhere(bad)[0].tolist()}: max={delta.max()}")
    return float(delta.max(initial=0))


def freeze(out):
    fixed = sources()
    writer = W["Writer"](out, "long")
    g = runpy.run_path(str(HERE / "generate.py"))
    raw, controls = upstream(g)
    weights = S["weights"]()
    evidence = []
    for kind, layer in CASES:
        label = f"{kind}-{layer}"
        source = raw[layer]
        x = source["input"] if kind == "upstream" else formula(N)
        history = {}
        ref = stations(weights[layer], x, history=history)
        brief = {"case": label, "points": list(ref)}
        sealed = {"inputs": x, **history}
        if kind == "upstream":
            brief["masks"] = visible(source["selection"], ref)
            brief["upstream_max"] = max(
                agreement(obs["output"], source["output"][n - 1], f"{label} HF M={n}")
                for n, obs in ref.items()
            )
            sealed["upstream_output"] = source["output"]
            sealed["upstream_selected"] = source["selection"][-2:]
        small = []
        for n, row in ref.items():
            if n <= 10:
                for k, v in small64(weights[layer], x[:n]).items():
                    small.append(agreement(row[k], v, f"{label} FP64 M={n} {k}"))
            for k, v in row.items():
                if not np.isfinite(v).all():
                    raise ValueError(f"nonfinite {label} {n} {k}")
                sealed[f"{n}_{k}"] = v
        brief.update(fp64_checks=len(small), fp64_max=max(small))
        print(brief, flush=True)
        evidence.append(brief)
        writer.publish(label + ".npz", pack(sealed), 8 << 20)
    if (
        sources() != fixed
        or any(sha(MODEL / k) != v for k, v in g["EXPECTED"].items())
        or sha(Path(g["hf"].__file__)) != g["MODELING"]
    ):
        raise ValueError("reference source changed")
    out_data = {
        "schema": "tiny-y07-qsa-v2",
        "selector": "stable-index-v1",
        "ids": [(17 * i + 42) % 8192 for i in range(N)],
        "cases": evidence,
        "controls": controls,
        "sources": fixed,
        "modeling": g["MODELING"],
        "files": g["EXPECTED"],
        "numpy": np.__version__,
        "torch": g["torch"].__version__,
        "transformers": g["transformers"].__version__,
        "threads": g["torch"].get_num_threads(),
        "artifacts": dict(writer.files),
    }
    writer.publish("reference.json", W["encode"](out_data), 256 << 10, terminal=True)
    return sha(out / "reference.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    print(freeze(parser.parse_args().out))
