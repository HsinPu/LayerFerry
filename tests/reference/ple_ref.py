"""Y07 RAM PLE: absolute-prefix oracle, independent of Rust or its cache."""

import argparse
import runpy
from contextlib import ExitStack
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N = runpy.run_path(str(HERE / "norm_ref.py"))
P = runpy.run_path(str(HERE / "check_ple_hc.py"))
W, sha = N["W"], N["sha"]
IDS = P["IDS"]
HEAD = "d491a55fd6cf8d704fb47e8a6f986722e372c6b0b38817a9bef691b30c6469af"
SHAPES = {
    "window": (3,),
    "rows": (16,),
    "bits": (16,),
    "embedding": (16,),
    "raw_key": (32,),
    "key": (32,),
    "query": (32,),
    "value": (8,),
    "scores": (4,),
    "gates": (4,),
    "gated": (32,),
    "input": (32,),
    "pre": (32,),
    "conv": (32,),
    "history": (9, 32),
    "output": (32,),
}


def window(pos):
    prior = []
    for token in reversed(IDS[:pos]):
        if token == 248044:
            break
        prior.append(token)
    return [IDS[pos], *(prior + [248044] * 2)[:2]]


def gates(s):
    if not np.isfinite(s).all():
        raise ValueError("invalid PLE score")
    return 1 / (1 + np.exp(-np.sign(s) * np.sqrt(np.maximum(abs(s), 1e-6))))


def formula(tensor, table, x, pos, hist, dtype):
    def param(k):
        return tensor("layers.1.ple." + k + ".weight").astype(dtype)

    def constants(k):
        return tensor("layers.1.ple.ple_embedding." + k).tolist()

    def norm(v, k):
        u = v.reshape(4, 8)
        return (u / np.sqrt(np.mean(u * u, axis=1, keepdims=True) + dtype(1e-6))).ravel() * (
            1 + param(k)
        )

    ids = window(pos)
    a, b, c = [
        (token * m) % (1 << 64) for token, m in zip(ids, constants("layer_multipliers"), strict=True)
    ]
    rows = np.array(
        [
            o + ((a ^ b) if i < 8 else (a ^ b ^ c)) % s
            for i, (o, s) in enumerate(
                zip(constants("ngram_heads_offsets"), constants("ngram_heads_vocab_sizes"), strict=True)
            )
        ]
    )
    bits = table[rows]
    if pos == 2 and W["digest"](bits.tobytes()) != HEAD:
        raise ValueError("head order")
    e = P["decode"](bits).astype(dtype)
    raw = param("key_proj") @ e
    key = norm(raw, "norm_key")
    query = norm(x.astype(dtype), "norm_query")
    v = param("value_proj") @ e
    scores = (key * query).reshape(4, 8).sum(axis=1) / np.sqrt(dtype(8))
    g = gates(scores)
    gated = np.outer(g, v).ravel()
    u = norm(gated, "norm_conv")
    hist.append(u)
    taps = np.stack(hist[-10::3], axis=1)
    pre = np.sum(taps * param("conv1d")[:, 0, :], axis=1)
    conv = pre / (1 + np.exp(-pre))
    output = x.astype(dtype) + (gated + conv)
    return {
        "window": np.array(ids),
        "rows": rows,
        "bits": bits,
        "embedding": e,
        "raw_key": raw,
        "key": key,
        "query": query,
        "value": v,
        "scores": scores,
        "gates": g,
        "gated": gated,
        "input": u,
        "pre": pre,
        "conv": conv,
        "history": np.stack(hist[-9:]),
        "output": output,
    }


def schema():
    g = runpy.run_path(str(HERE / "generate.py"))
    if (
        any(sha(N["MODEL"] / k) != v for k, v in g["EXPECTED"].items())
        or sha(Path(g["hf"].__file__)) != g["MODELING"]
    ):
        raise ValueError("untrusted Tiny source")
    return {
        "schema": "ple-ram-v1",
        "ids": IDS,
        "head": HEAD,
        "files": g["EXPECTED"],
        "modeling": g["MODELING"],
        "torch": str(g["torch"].__version__),
        "numpy": np.__version__,
        "sources": {
            k: sha(HERE / k)
            for k in ("generate.py", "check_ple_hc.py", "norm_ref.py", "ple_ref.py", "retention.py")
        },
    }


def cold():
    g = runpy.run_path(str(HERE / "generate.py"))
    t = g["torch"]
    model = g["load"](N["MODEL"])
    layer = model.model.language_model.layers[1]
    obs = {}

    def hook(name, operand):
        def save(module, args, output):
            if name in obs:
                raise ValueError("duplicate hook")
            v = args[0] if operand else output
            obs[name] = v.detach().cpu().numpy().copy().reshape(10, -1)

        return save

    ple = layer.ple
    with ExitStack() as stack, t.inference_mode():
        for name, op, arg in [
            ("x", ple, True),
            ("rows", ple.ple_embedding.ngram_embedding, True),
            ("embedding", ple.key_proj, True),
            ("raw_key", ple.key_proj, False),
            ("key", ple.norm_key, False),
            ("query", ple.norm_query, False),
            ("value", ple.value_proj, False),
            ("gated", ple.norm_conv, True),
            ("input", ple.norm_conv, False),
            ("output", layer.attn_hyper_connection, True),
        ]:
            stack.callback(op.register_forward_hook(hook(name, arg)).remove)
        ids = t.tensor([IDS], dtype=t.long)
        pred = model(input_ids=ids, attention_mask=t.ones_like(ids), use_cache=False, logits_to_keep=1)
        if pred.cache is not None or not pred.logits.isfinite().all():
            raise ValueError("bad cold pass")
    return obs


def generate(out):
    meta = schema()
    obs = cold()
    tensor, table, _ = P["load"]()
    data = {}
    peak = {"fp64": 0.0, "upstream": 0.0}

    def verify(label, key, a, b):
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(key)
        if key in ("rows", "window", "bits", "embedding"):
            if not np.array_equal(a, b):
                raise ValueError(f"wrong {key} at {pos}")
        elif not np.allclose(a, b, atol=1e-5, rtol=1e-5):
            raise ValueError(f"{label} mismatch {key} at {pos}")
        peak[label] = max(peak[label], float(np.max(abs(a - b))))

    for source, inputs in [
        ("upstream", obs["x"]),
        ("formula", N["formula"](np.arange(320)).reshape(10, 32)),
    ]:
        histories = [[np.zeros(32, dtype=d) for _ in range(9)] for d in (np.float32, np.float64)]
        rows = []
        for pos, x in enumerate(inputs):
            values, wide = [
                formula(tensor, table, x, pos, h, d)
                for h, d in zip(histories, (np.float32, np.float64), strict=True)
            ]
            for k, v in values.items():
                if v.shape != SHAPES[k]:
                    raise ValueError(k)
                verify("fp64", k, v, wide[k])
                if source == "upstream" and k in obs:
                    verify("upstream", k, v, obs[k][pos])
            rows.append({"x": x.tolist(), "fields": {k: v.tolist() for k, v in values.items()}})
        data[source] = rows
    if schema() != meta:
        raise ValueError("changed source")
    w = W["Writer"](out, "short")
    w.publish("rows.json", W["encode"](data), 1 << 20)
    meta.update(maxima=peak, artifacts=dict(w.files))
    w.publish("reference.json", W["encode"](meta), 256 << 10, terminal=True)
    print(peak)
    print(sha(out / "reference.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    generate(parser.parse_args().out)
