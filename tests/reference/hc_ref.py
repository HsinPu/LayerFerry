"""Freeze independent Tiny HC operands and FP32 stages; never launch Rust here."""

import argparse
import hashlib
import runpy
from contextlib import ExitStack
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N = runpy.run_path(str(HERE / "norm_ref.py"))
W = N["W"]
SITES = [f"layers.{i}.{kind}_hyper_connection" for i in range(8) for kind in ("attn", "mlp")] + [
    "hyper_connection_mixer"
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def formula(x, y, weights, dtype=np.float32):
    w, d, u, b = (None if v is None else v.astype(dtype) for v in weights)
    x = x.astype(dtype)
    lanes = x.reshape(4, 8)
    n = (lanes / np.sqrt(np.mean(lanes * lanes, axis=1, keepdims=True) + dtype(1e-6))).ravel() * (1 + w)
    down = d @ n
    z = down / 4
    latent = z / (1 + np.exp(-z))
    up = u @ latent
    coeff = 1 / (1 + np.exp(-up))
    mixed = (coeff * n).reshape(4, 8).mean(axis=0)
    out = {"norm": n, "down": down, "latent": latent, "up": up, "coeff": coeff, "mixed": mixed}
    if b is not None:
        raw = b @ n
        gate = 2 / (1 + np.exp(-raw / 4))
        out.update(inject=raw, gate=gate, residual=x + (gate[:, None] * y.astype(dtype)).ravel())
    return out


def schema():
    g = runpy.run_path(str(HERE / "generate.py"))
    files = {f: sha(N["MODEL"] / f) for f in g["EXPECTED"]}
    if files != g["EXPECTED"] or sha(Path(g["hf"].__file__)) != g["MODELING"]:
        raise ValueError("untrusted Tiny files")
    return {
        "schema": "tiny-hc-v1",
        "sites": SITES,
        "ids": N["IDS"],
        "files": files,
        "modeling": g["MODELING"],
        "torch": str(g["torch"].__version__),
        "numpy": np.__version__,
        "sources": {
            f: sha(HERE / f) for f in ("hc_ref.py", "generate.py", "norm_ref.py", "retention.py")
        },
    }


def inputs(g):
    t = g["torch"]
    model = g["load"](N["MODEL"])
    lang = model.model.language_model
    observed = {}

    def watch(key, mod, stack):
        def hook(module, args, out):
            if key in observed:
                raise ValueError("duplicate hook")

            def arr(a):
                return a.detach().cpu().numpy().copy()[0]

            if key in SITES:
                observed[key] = (
                    (arr(args[0]), arr(out[0]), arr(out[2]))
                    if isinstance(out, tuple)
                    else (arr(args[0]), arr(out), None)
                )
            else:
                observed[key] = arr(out[0] if isinstance(out, tuple) else out)

        stack.callback(mod.register_forward_hook(hook).remove)

    with t.inference_mode(), ExitStack() as stack:
        for name in SITES:
            watch(name, lang.get_submodule(name), stack)
        for i, layer in enumerate(lang.layers):
            watch(2 * i, layer.self_attn if i % 4 == 3 else layer.linear_attn, stack)
            watch(2 * i + 1, layer.mlp, stack)
            watch(("end", i), layer, stack)
        ids = t.tensor([N["IDS"]], dtype=t.long)
        pred = model(input_ids=ids, attention_mask=t.ones_like(ids), use_cache=False, logits_to_keep=1)
        if pred.cache is not None or not pred.logits.isfinite().all():
            raise ValueError("bad upstream")
    return observed


def generate(out):
    meta = schema()
    g = runpy.run_path(str(HERE / "generate.py"))
    obs = inputs(g)
    raw = g["load_file"](N["MODEL"] / "model.safetensors", device="cpu")
    maxima = {"fp64": 0.0, "upstream": 0.0}
    cases = []

    def verify(key, a, b):
        if (
            a.shape != b.shape
            or not np.isfinite(a).all()
            or not np.isfinite(b).all()
            or not np.allclose(a, b, rtol=1e-5, atol=1e-5)
        ):
            raise ValueError(f"{key} mismatch at {name} row {r}")
        maxima[key] = max(maxima[key], float(np.max(abs(a - b))))

    for i, name in enumerate(SITES):
        x, mixed, gate = obs[name]

        def weight(k, site=name):
            return raw[N["PREFIX"] + site + "." + k + ".weight"].float().numpy()

        weights = (
            weight("hc_norm"),
            weight("input_mix_weight_down"),
            weight("input_mix_weight_up"),
            weight("block_inject_weight") if i < 16 else None,
        )
        for r in range(9):
            if r < 4:
                v = x[r]
                y = obs[i][r] if i < 16 else None
            else:
                v = N["formula"](np.arange(32) + 32 * i).copy()
                if r < 8:
                    v.reshape(4, 8)[np.arange(4) != r - 4] = 0
                y = N["formula"](np.arange(8) + 8 * r) if i < 16 else None
            ref = formula(v, y, weights)
            cross = formula(v, y, weights, np.float64)
            for k, value in ref.items():
                verify("fp64", value, cross[k])
            if r < 4:
                verify("upstream", ref["mixed"], mixed[r])
                if i < 16:
                    verify("upstream", ref["gate"], gate[r])
                    end = obs[("end", i // 2)] if i % 2 else obs[SITES[i + 1]][0]
                    verify("upstream", ref["residual"], end[r])
            cases.append(
                {
                    "site": i,
                    "row": r,
                    "x": v.tolist(),
                    "y": None if y is None else y.tolist(),
                    "fields": {k: a.tolist() for k, a in ref.items()},
                }
            )
    if schema() != meta:
        raise ValueError("source changed")
    writer = W["Writer"](out, "short")
    writer.publish("cases.json", W["encode"](cases), 2 << 20)
    meta.update(maxima=maxima, artifacts=dict(writer.files))
    writer.publish("reference.json", W["encode"](meta), 256 << 10, terminal=True)
    print(len(cases), maxima)
    print(sha(out / "reference.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    generate(parser.parse_args().out)
