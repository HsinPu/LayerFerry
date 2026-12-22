"""Y07 Tiny LM head: freeze last-mixer inputs and full vocabulary without Rust."""

import argparse
import runpy
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
H = runpy.run_path(str(HERE / "hc_ref.py"))
N, W, sha = H["N"], H["W"], H["sha"]
VOCAB = 248320
STOPS = [248044, 248046]
COUNT = 9


def project(weight, hidden):
    if weight.shape != (VOCAB, 8) or hidden.ndim != 2 or hidden.shape[1] != 8 or not len(hidden):
        raise ValueError("bad head layout")
    # Reduce the eight products in FP32, not via the candidate or a device kernel.
    scores = np.stack([(weight * row).sum(axis=1) for row in hidden])
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite head")
    return scores


def schema():
    upstream = H["schema"]()
    return {
        "schema": "tiny-head-v1",
        "ids": N["IDS"],
        "vocab": VOCAB,
        "stops": STOPS,
        "count": COUNT,
        "modeling": upstream["modeling"],
        "files": upstream["files"],
        "torch": upstream["torch"],
        "numpy": np.__version__,
        "sources": {
            k: sha(HERE / k)
            for k in ("head_ref.py", "hc_ref.py", "norm_ref.py", "generate.py", "retention.py")
        },
    }


def weights():
    g = runpy.run_path(str(HERE / "generate.py"))
    raw = g["load_file"](N["MODEL"] / "model.safetensors", device="cpu")

    def get(k):
        return raw[k + ".weight"].float().numpy()

    mix = [
        get(N["PREFIX"] + "hyper_connection_mixer." + k)
        for k in ("hc_norm", "input_mix_weight_down", "input_mix_weight_up")
    ]
    head = get("lm_head")
    embedding = get(N["PREFIX"] + "embed_tokens")
    if np.array_equal(head, embedding):
        raise ValueError("embedding control unavailable")
    return (*mix, None), head, embedding


def cold():
    g = runpy.run_path(str(HERE / "generate.py"))
    t = g["torch"]
    model = g["load"](N["MODEL"])
    seen = []

    def capture(module, args, result):
        seen.append((args[0].detach().numpy()[0].copy(), result.detach().numpy()[0].copy()))

    hook = model.model.language_model.hyper_connection_mixer.register_forward_hook(capture)
    try:
        with t.inference_mode():
            ids = t.tensor([N["IDS"]], dtype=t.long)
            pred = model(
                input_ids=ids,
                attention_mask=t.ones_like(ids),
                use_cache=False,
                logits_to_keep=len(N["IDS"]),
            )
            scores = pred.logits[0].numpy().copy()
            if pred.cache is not None or scores.shape != (4, VOCAB) or len(seen) != 1:
                raise ValueError("bad cold observation")
    finally:
        hook.remove()
    return *seen[0], scores


def verify(a, b):
    if (
        a.shape != b.shape
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
        or not np.allclose(a, b, atol=1e-5, rtol=1e-5)
    ):
        raise ValueError("reference mismatch")
    if a.shape[-1] == VOCAB and not np.array_equal(a.argmax(axis=1), b.argmax(axis=1)):
        raise ValueError("different greedy ID")
    return float(np.max(abs(a - b)))


def mixed(x, params, dtype):
    return np.stack([H["formula"](row, None, params, dtype)["mixed"] for row in x])


def generate(out):
    meta = schema()
    x, h, observed = cold()
    params, head, embedding = weights()
    inputs = np.vstack((x, N["formula"](np.arange(128)).reshape(4, 32), np.zeros((1, 32), np.float32)))
    hidden = mixed(inputs, params, np.float32)
    scores = project(head, hidden)
    wide = mixed(inputs, params, np.float64)
    peaks = {
        "upstream_hidden": verify(hidden[:4], h),
        "upstream_logits": verify(scores[:4], observed),
        "fp64_hidden": verify(hidden, wide),
        "fp64_logits": verify(scores, project(head.astype("f8"), wide)),
    }
    if schema() != meta:
        raise ValueError("source changed")
    w = W["Writer"](out, "long")
    for key, v in [
        ("x", inputs),
        ("hidden", hidden),
        ("logits", scores),
        ("embedding", project(embedding, hidden)),
    ]:
        w.publish(key + ".f32", v.astype("<f4").tobytes(), COUNT * VOCAB * 4)
    meta.update(maxima=peaks, argmax=scores.argmax(axis=1).tolist(), artifacts=dict(w.files))
    w.publish("reference.json", W["encode"](meta), 256 << 10, terminal=True)
    print(peaks, meta["argmax"])
    print(sha(out / "reference.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    generate(p.parse_args().out)
