"""Freeze the eight Tiny MoE layers without importing or invoking a candidate."""

import argparse
import runpy
from contextlib import ExitStack
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N = runpy.run_path(str(HERE / "norm_ref.py"))
W, sha = N["W"], N["sha"]
SHAPES = {
    "logits": (32,),
    "prob": (32,),
    "top": (9,),
    "mass": (8,),
    "den": (1,),
    "weights": (8,),
    "gate": (9, 128),
    "up": (9, 128),
    "product": (9, 128),
    "down": (9, 8),
    "shared_logit": (1,),
    "scale": (1,),
    "shared": (8,),
    "routed": (8,),
    "output": (8,),
}


def route(logits):
    if logits.shape != (32,) or not np.isfinite(logits).all():
        raise ValueError("invalid router")
    p = np.exp(logits - logits.max())
    p /= p.sum()
    ids = np.argsort(-p, kind="stable")[:9]
    mass = p[ids[:8]]
    s = mass.sum()
    return p, ids, s, mass / s


def formula(t, x, dtype=np.float32, selected=None):
    x = x.astype(dtype)
    logits = t["gate.weight"].astype(dtype) @ x
    prob, top, _, _ = route(logits)
    # Numerical cross-check holds the discrete FP32 dispatch fixed.
    if selected is not None:
        top = selected
    ids = top[:8]
    mass = prob[ids]
    den = mass.sum()
    weights = mass / den
    pair = t["experts.gate_up_proj"][ids].astype(dtype) @ x
    g, u = np.split(pair, 2, axis=1)
    gate = np.vstack((g, t["shared_expert.gate_proj.weight"].astype(dtype) @ x))
    up = np.vstack((u, t["shared_expert.up_proj.weight"].astype(dtype) @ x))
    product = gate / (1 + np.exp(-gate)) * up
    matrices = np.concatenate(
        (t["experts.down_proj"][ids], t["shared_expert.down_proj.weight"][None])
    ).astype(dtype)
    down = (matrices @ product[:, :, None])[:, :, 0]
    raw = t["shared_expert_gate.weight"].astype(dtype) @ x
    scale = 1 / (1 + np.exp(-raw))
    shared = down[8] * scale
    routed = (weights[:, None] * down[:8]).sum(axis=0)
    return {
        "logits": logits,
        "prob": prob,
        "top": top,
        "mass": mass,
        "den": np.array([den]),
        "weights": weights,
        "gate": gate,
        "up": up,
        "product": product,
        "down": down,
        "shared_logit": raw,
        "scale": scale,
        "shared": shared,
        "routed": routed,
        "output": routed + shared,
    }


def schema():
    g = runpy.run_path(str(HERE / "generate.py"))
    if (
        any(sha(N["MODEL"] / k) != v for k, v in g["EXPECTED"].items())
        or sha(Path(g["hf"].__file__)) != g["MODELING"]
    ):
        raise ValueError("changed Tiny source")
    return {
        "schema": "tiny-moe-v1",
        "ids": N["IDS"],
        "files": g["EXPECTED"],
        "modeling": g["MODELING"],
        "torch": str(g["torch"].__version__),
        "numpy": np.__version__,
        "sources": {
            p: sha(HERE / p)
            for p in ("moe_ref.py", "check_moe.py", "generate.py", "norm_ref.py", "retention.py")
        },
    }


def cold():
    g = runpy.run_path(str(HERE / "generate.py"))
    t = g["torch"]
    model = g["load"](N["MODEL"])
    obs = {}

    def watch(key):
        def save(module, args, out):
            if key in obs:
                raise ValueError("duplicate observation")
            if key[1] == "mlp":
                values = (args[0], out)
            else:
                values = (out[2], out[1])
            obs[key] = tuple(a.detach().reshape(4, 8).cpu().numpy().copy() for a in values)

        return save

    with t.inference_mode(), ExitStack() as stack:
        for i, layer in enumerate(model.model.language_model.layers):
            for name, module in [("mlp", layer.mlp), ("router", layer.mlp.gate)]:
                stack.callback(module.register_forward_hook(watch((i, name))).remove)
        ids = t.tensor([N["IDS"]], dtype=t.long)
        pred = model(input_ids=ids, attention_mask=t.ones_like(ids), use_cache=False, logits_to_keep=1)
        if pred.cache is not None or not pred.logits.isfinite().all():
            raise ValueError("invalid cold pass")
    return obs


def generate(out):
    meta = schema()
    obs = cold()
    params = runpy.run_path(str(HERE / "check_moe.py"))["load"](N["MODEL"])
    cases = []
    peak = {"fp64": 0.0, "upstream": 0.0}

    def check(label, a, b):
        if (
            a.shape != b.shape
            or not np.isfinite(a).all()
            or not np.isfinite(b).all()
            or not np.allclose(a, b, atol=1e-5, rtol=1e-5)
        ):
            raise ValueError(f"{label} mismatch {layer}/{row}")
        peak[label] = max(peak[label], float(np.max(abs(a - b))))

    for row in range(8):
        for layer in range(8):
            inputs, outputs = obs[layer, "mlp"]
            ids, weights = obs[layer, "router"]
            x = inputs[row] if row < 4 else N["formula"](np.arange(8) + 8 * ((row - 4) * 8 + layer))
            fields = formula(params[layer], x)
            wide = formula(params[layer], x, np.float64, fields["top"])
            for k, shape in SHAPES.items():
                if fields[k].shape != shape:
                    raise ValueError(k)
                if k != "top":
                    check("fp64", fields[k], wide[k])
            if row < 4:
                if not np.array_equal(ids[row], fields["top"][:8]):
                    raise ValueError(f"upstream routing {layer}/{row}")
                check("upstream", weights[row], fields["weights"])
                check("upstream", outputs[row], fields["output"])
            cases.append(
                {
                    "layer": layer,
                    "row": row,
                    "x": x.tolist(),
                    "fields": {k: v.tolist() for k, v in fields.items()},
                }
            )
    if schema() != meta:
        raise ValueError("source changed")
    w = W["Writer"](out, "short")
    w.publish("cases.json", W["encode"](cases), 8 << 20)
    meta.update(maxima=peak, artifacts=dict(w.files))
    w.publish("reference.json", W["encode"](meta), 256 << 10, terminal=True)
    print(len(cases), peak)
    print(sha(out / "reference.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    generate(p.parse_args().out)
