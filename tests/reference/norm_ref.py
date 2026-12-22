"""Y07 Embedding/RMSNorm. Compute all expectations offline without calling Rust."""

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
W = runpy.run_path(str(HERE / "retention.py"))
IDS = [42, 59, 76, 93]
BOUNDARY = [0, 42, 248319]
PREFIX = "model.language_model."


def sites():
    # name -> channels per call, reduction width, direct gamma, calls in a 4-token prefix
    result = {}
    for i in range(8):
        path = f"layers.{i}."
        if i == 1:
            for name in ("norm_key", "norm_query", "norm_conv"):
                result[path + "ple." + name] = (32, 8, False, 4)
        result[path + "attn_hyper_connection.hc_norm"] = (32, 8, False, 4)
        if i in (3, 7):
            for name, width, num in (
                ("k_norm", 64, 8),
                ("indexer.q_layernorm", 128, 16),
                ("indexer.k_layernorm", 128, 1),
                ("q_norm", 64, 64),
            ):
                result[path + "self_attn." + name] = (width, width, False, num)
        else:
            result[path + "linear_attn.norm"] = (32, 32, True, 32)
        result[path + "mlp_hyper_connection.hc_norm"] = (32, 8, False, 4)
    result["hyper_connection_mixer.hc_norm"] = (32, 8, False, 4)
    return result


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def weights():
    g = runpy.run_path(str(HERE / "generate.py"))
    if any(sha(MODEL / k) != d for k, d in g["EXPECTED"].items()):
        raise ValueError("unexpected Tiny input")
    raw = g["load_file"](MODEL / "model.safetensors", device="cpu")
    result = {}
    for name, (width, _, _, _) in sites().items():
        w = raw[PREFIX + name + ".weight"].float().numpy().copy()
        if w.shape != (width,) or not np.isfinite(w).all():
            raise ValueError(f"bad gamma {name}")
        result[name] = w
    table = raw[PREFIX + "embed_tokens.weight"].float().numpy()
    if table.shape != (248320, 8) or not np.isfinite(table).all():
        raise ValueError("invalid embedding table")
    return result, table


def formula(i):
    return (((37 * i + 11) % 127 - 63) / 64).astype("<f4")


def embedding(table, ids):
    if not ids or any(type(i) is not int or not 0 <= i < 248320 for i in ids):
        raise ValueError("outside vocabulary")
    ix = np.array(ids, dtype=np.int64)
    values = table[ix] if table is not None else formula(ix[:, None] * 8 + np.arange(8))
    return np.tile(values, (1, 4))


def reference(x, w, group, direct):
    if (
        x.ndim != 2
        or x.dtype != np.float32
        or not x.size
        or w.dtype != np.float32
        or w.shape != (x.shape[1],)
        or group <= 0
        or w.size % group
        or not np.isfinite(x).all()
        or not np.isfinite(w).all()
    ):
        raise ValueError("invalid RMSNorm input")
    gamma = w.copy() if direct else w + np.float32(1)
    groups = x.reshape(-1, group)
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        inv = np.reciprocal(
            np.sqrt(
                np.mean(groups * groups, axis=1, keepdims=True, dtype=np.float32) + np.float32(1e-6)
            )
        )
        y = (groups * inv).reshape(x.shape) * gamma
    return gamma, y


def cross64(x, w, group, direct, y):
    if x.shape != y.shape or not np.isfinite(y).all():
        raise ValueError("invalid FP64 comparison")
    maximum = 0.0
    for i, row in enumerate(x):
        for j in range(0, len(row), group):
            denom = math.sqrt(math.fsum(float(v) ** 2 for v in row[j : j + group]) / group + 1e-6)
            for col in range(j, j + group):
                scale = float(w[col]) if direct else 1.0 + float(w[col])
                expected = float(row[col]) * scale / denom
                delta = abs(float(y[i, col]) - expected)
                if not math.isfinite(delta) or delta > 1e-5 + 1e-5 * abs(expected):
                    raise ValueError(f"FP64 mismatch row {i}, column {col}")
                maximum = max(maximum, delta)
    return maximum


def cold(params, table):
    g = runpy.run_path(str(HERE / "generate.py"))
    t, hf = g["torch"], g["hf"]
    model = g["load"](MODEL)
    language = model.model.language_model
    modules = {
        k: v
        for k, v in language.named_modules()
        if isinstance(v, (hf.Qwen4MoeTextRMSNorm, hf.Qwen4MoeTextRMSNormGated))
    }
    spec = sites()
    if modules.keys() != spec.keys():
        raise ValueError("wrong upstream RMSNorm sites")
    result = {}

    def hook(name):
        width, group, direct, count = spec[name]

        def save(module, args, output):
            if name in result or args[0].shape[-1] != width or output.shape != args[0].shape:
                raise ValueError(f"bad hook {name}")
            if direct:
                if module.activation != "sigmoid" or module.variance_epsilon != 1e-6:
                    raise ValueError("bad GDN gate")
            elif (module.group_size or width) != group or module.eps != 1e-6:
                raise ValueError("bad grouping or epsilon")
            x = args[0].reshape(count, width).float().numpy().copy()
            observed = output.reshape(count, width).float().numpy().copy()
            gamma, y = reference(x, params[name], group, direct)
            z = (
                args[1].reshape(count, width).float().numpy().copy()
                if direct
                else np.empty((0, width), dtype="<f4")
            )
            target = y / (1 + np.exp(-z)) if direct else y
            if (
                not np.isfinite(observed).all()
                or not np.isfinite(z).all()
                or not np.allclose(observed, target, rtol=1e-5, atol=1e-5)
            ):
                raise ValueError(f"upstream RMSNorm disagreement {name}")
            result[name] = {
                "x": x,
                "y": y,
                "raw": params[name],
                "gamma": gamma,
                "group": group,
                "direct": direct,
                "z": z,
                "upstream": observed,
                "fp64_max": cross64(x, params[name], group, direct, y),
            }

        return save

    with t.inference_mode(), ExitStack() as stack:
        ids = t.tensor([IDS], dtype=t.long)
        for name, module in modules.items():
            stack.callback(module.register_forward_hook(hook(name)).remove)
        logits = model(
            input_ids=ids, attention_mask=t.ones_like(ids), use_cache=False, logits_to_keep=1
        )
        if (
            logits.cache is not None
            or not t.isfinite(logits.logits).all()
            or result.keys() != spec.keys()
        ):
            raise ValueError("incomplete cold pass")
        check = language.embed_tokens(t.tensor(BOUNDARY)).numpy()
        if not np.array_equal(check, embedding(table, BOUNDARY)[:, :8]) or not np.array_equal(
            result["layers.0.attn_hyper_connection.hc_norm"]["x"], embedding(table, IDS)
        ):
            raise ValueError("upstream embedding disagreement")
    return result


def synthetic():
    result = {}
    for idx, (name, (width, group, direct, _)) in enumerate(sites().items()):
        x = np.empty((5, width), dtype="<f4")
        x[0] = 0
        x[1] = 1
        x[2] = formula(np.arange(width))
        x[3] = formula(np.arange(width) + idx * width) / 1024
        x[4] = np.tile(embedding(None, [42])[0], width // 32)
        w = np.full_like(x, float(direct))
        w[2:] = np.tile(np.array([-0.5, 0.25], dtype="<f4"), width // 2)
        gamma = np.empty_like(x)
        y = np.empty_like(x)
        err = 0.0
        for i in range(x.shape[0]):
            gamma[i], y[i : i + 1] = reference(x[i : i + 1], w[i], group, direct)
            err = max(err, cross64(x[i : i + 1], w[i], group, direct, y[i : i + 1]))
        item = {
            "x": x,
            "y": y,
            "raw": w,
            "gamma": gamma,
            "group": group,
            "direct": direct,
            "fp64_max": err,
        }
        if direct:
            item["gate0"] = y * np.float32(0.5)
        result[name] = item
    return result


def validate(name, v, params):
    width, group, direct, rows = sites()[name]
    x = v["x"]
    if (
        x.shape != (rows, width)
        or v["group"] != group
        or v["direct"] is not direct
        or not np.array_equal(v["raw"], params[name])
        or v["upstream"].shape != x.shape
        or v["z"].shape != ((rows if direct else 0), width)
    ):
        raise ValueError(f"inconsistent site {name}")
    gamma, y = reference(x, params[name], group, direct)
    target = y / (1 + np.exp(-v["z"])) if direct else y
    if (
        not np.array_equal(v["gamma"], gamma)
        or not np.array_equal(v["y"], y)
        or not np.isfinite(v["z"]).all()
        or not np.isfinite(v["upstream"]).all()
        or not np.allclose(v["upstream"], target, atol=1e-5, rtol=1e-5)
        or cross64(x, params[name], group, direct, y) != v["fp64_max"]
    ):
        raise ValueError(f"inconsistent values {name}")


def serial(d):
    return {
        name: {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in site.items()}
        for name, site in d.items()
    }


def seal(observed, params, table):
    if observed.keys() != sites().keys():
        raise ValueError("incomplete norm sites")
    for name, station in observed.items():
        validate(name, station, params)
    if not np.array_equal(
        observed["layers.0.attn_hyper_connection.hc_norm"]["x"], embedding(table, IDS)
    ):
        raise ValueError("bad input to first HC")
    return W["encode"](
        {
            "original": serial(observed),
            "formula": serial(synthetic()),
            "embeddings": {
                k: embedding(source, BOUNDARY).tolist()
                for k, source in (("original", table), ("formula", None))
            },
        }
    )


def schema():
    g = runpy.run_path(str(HERE / "generate.py"))
    if sha(Path(g["hf"].__file__)) != g["MODELING"]:
        raise ValueError("unexpected modeling source")
    return {
        "schema": "tiny-y07-norm-v1",
        "ids": IDS,
        "boundaries": BOUNDARY,
        "invalid": 248320,
        "dtype": "fp32",
        "eps": 1e-6,
        "rtol": 1e-5,
        "atol": 1e-5,
        "threads": 1,
        "files": g["EXPECTED"],
        "modeling": g["MODELING"],
        "spec": {k: list(v) for k, v in sites().items()},
        "formula_rows": ["zero", "ones", "f08", "small", "embedding42"],
        "sources": {name: sha(HERE / name) for name in ("norm_ref.py", "generate.py", "retention.py")},
        "versions": {k: g[k].__version__ for k in ("torch", "transformers", "safetensors")}
        | {"numpy": np.__version__},
    }


def freeze(out):
    writer = W["Writer"](out, "short")
    meta = schema()
    raw, table = weights()
    data = seal(cold(raw, table), raw, table)
    writer.publish("stations.json", data, 4 << 20)
    if meta != schema() or any(sha(MODEL / k) != d for k, d in meta["files"].items()):
        raise ValueError("norm reference dependencies changed")
    meta["artifacts"] = dict(writer.files)
    writer.publish("reference.json", W["encode"](meta), 256 << 10, terminal=True)
    return sha(out / "reference.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    print(freeze(ap.parse_args().out))
