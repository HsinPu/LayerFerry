"""Build an independent, offline Tiny CPU oracle. Never imports or calls LayerFerry."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
                  TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="")
import numpy as np
import safetensors
from safetensors.torch import load_file
import torch
import transformers
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf

EXPECTED = {
    "config.json": "d864ee062748b00ce306055bacb6abb1f9eee2d4d2d47e44cd2493c27b621c81",
    "generation_config.json": "fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc",
    "model.safetensors": "0a43fc910c88c8761276cb09a8127961a1a621f1e698a890ba714f163e7f436f",
}
MODELING = "9ff17dd92320b081b148e2352faa71d75ced1ae7f091bd5929bbba84869bc947"


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(root):
    require(sha(Path(hf.__file__)) == MODELING, "unexpected Transformers implementation")
    require({k: sha(root / k) for k in EXPECTED} == EXPECTED, "wrong snapshot")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    model, info = hf.Qwen4MoeForConditionalGeneration.from_pretrained(
        str(root), local_files_only=True, use_safetensors=True, dtype=torch.float32,
        attn_implementation="eager", experts_implementation="eager", output_loading_info=True,
    )
    require(not any(info.values()), f"incomplete load: {info}")
    raw = load_file(root / "model.safetensors", device="cpu")
    original = model.state_dict()
    require(len(raw) == 398 and sum(k.startswith("mtp.") for k in raw) == 31, "wrong tensor counts")
    prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."
    target = prefix + "weight"
    table = torch.cat([raw.pop(f"{prefix}shard_{i}.weight") for i in range(128)])
    raw[target] = table
    mapped = {k: v for k, v in raw.items() if not k.startswith("mtp.")}
    require(mapped.keys() == original.keys(), "incomplete model key mapping")
    for key, tensor in mapped.items():
        dst = original[key]
        dtype = torch.float32 if tensor.is_floating_point() else torch.int64
        require(dst.device.type == "cpu" and dst.dtype == dtype and torch.equal(dst, tensor.to(dtype)),
                f"weight conversion mismatch: {key}")
    return model.eval()


class Capture:
    """Record only the last real row at each hook, including the native selection order."""

    def __init__(self, model):
        self.values = {}
        layers = model.model.language_model.layers
        for i, layer in enumerate(layers):
            def save(name, fn, i=i):
                def capture(module, inputs, output):
                    self.values[f"{i}_{name}"] = fn(inputs, output).detach().cpu().numpy().copy()
                return capture
            attn = layer.self_attn if i % 4 == 3 else layer.linear_attn
            attn.register_forward_hook(save("attention_input", lambda x, y: x[0][0, -1]))
            attn.register_forward_hook(save("attention_output", lambda x, y:
                                            (y[0] if isinstance(y, tuple) else y)[0, -1]))
            layer.mlp.register_forward_hook(save("mlp_input", lambda x, y: x[0][0, -1]))
            layer.mlp.register_forward_hook(save("mlp_output", lambda x, y: y[0, -1]))
            layer.mlp.gate.register_forward_hook(save("experts", lambda x, y: y[2][-1]))
            layer.mlp.gate.register_forward_hook(save("weights", lambda x, y: y[1][-1]))
            layer.register_forward_hook(save("residual", lambda x, y: y[0, -1]))
            if i % 4 == 3:
                attn.indexer.register_forward_hook(save("selected_rows", lambda x, y: y[0, -1]))
        layers[1].ple.ple_embedding.ngram_embedding.register_forward_pre_hook(
            lambda module, x: self.capture("ple_rows", x[0][0, -1]))
        model.lm_head.register_forward_pre_hook(lambda module, x: self.capture("hidden", x[0][0, -1]))

    def capture(self, name, v):
        self.values[name] = v.detach().cpu().numpy().copy()


def fixtures(extended, long_decode):
    def fixed(n):
        return [(17 * t + 42) % 8192 for t in range(n)]
    yield "one", [42], 0, 1
    yield "ple", [7, 0, 42], 0, 2
    yield "separator", [7, 248044, 42], 0, 2
    yield "other-stop", [7, 248046, 42], 0, 1
    yield "bounds", [0, 248319], 0, 1
    yield "prompt", fixed(32), 0, 8
    yield "replay-prefix", fixed(39), 0, 8
    yield "greedy-one", [42], 8, 1
    yield "greedy-ple", [7, 0, 42], 8, 2
    yield "greedy", fixed(32), 8, 8
    if extended:
        for n in [4, 5, 9, 10, 255, 256, 257, 511, 512, 513, 2047, 2048, 2049, 2050, 2051, 2052, 2053, 4096]:
            yield f"length-{n}", fixed(n), 0, min(512, max(1, n - 1))
    if long_decode:
        yield "long-decode", fixed(4096), 128, 512


@torch.inference_mode()
def generate(args):
    root = args.model.resolve(strict=True)
    output = args.out.resolve()
    if not args.out.is_absolute() or output.is_relative_to(root) or output.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("use a new absolute evidence directory outside the checkout and model")
    output.mkdir()
    model = load(root)
    capture = Capture(model)
    evidence = dict(files=EXPECTED, versions=dict(torch=torch.__version__, python=sys.version.split()[0],
                    numpy=np.__version__, safetensors=safetensors.__version__, transformers=transformers.__version__),
                    model_source=MODELING, generator=sha(Path(__file__)), device="cpu", dtype="float32",
                    threads=torch.get_num_threads(), selector="native", cases=[],
                    extended=args.extended, long_decode=args.long_decode)
    native = hf.select_topk_indices
    boundary = []
    if args.stable_index:
        evidence["selector"] = "stable-index-v1"

    def select(scores, budget, **kwargs):
        # Y02: save the native FP32 scores BEFORE the budget cut. Only the tie
        # rule differs in the separate stable reference, never a chosen index.
        last = scores[0, -1]
        valid = last[torch.isfinite(last)]
        if valid.numel() > budget:
            ranked, indices = valid.sort(descending=True, stable=True)
            cutoff = ranked[budget - 1]
            boundary.append(dict(groups=len(valid), cutoff=float(cutoff),
                                 first_excluded=float(ranked[budget]),
                                 stable_excluded=int(indices[budget]),
                                 ties=torch.where(valid == cutoff)[0].tolist()))
        else:
            boundary.append(None)
        if args.stable_index:
            kwargs["deterministic"] = True
        return native(scores, budget, **kwargs)

    hf.select_topk_indices = select

    def evaluate(ids, total, cache=None, use_cache=False):
        capture.values.clear()
        boundary.clear()
        result = model(input_ids=torch.tensor([ids], dtype=torch.int64),
                       attention_mask=torch.ones((1, total), dtype=torch.int64),
                       use_cache=use_cache, cache=cache, logits_to_keep=1)
        vec = result.logits[0, -1]
        require(vec.shape == (248320,) and vec.isfinite().all().item(), "invalid next-token scores")
        require(len(capture.values) == 60, "missing layer observations")
        if use_cache:
            require(result.cache is not None and result.cache.get_seq_length() == total, "cache position")
        require(len(boundary) == 2, "expected two indexers")
        return dict(capture.values, logits=vec.cpu().numpy().copy()), result.cache

    for name, prompt, count, chunk in fixtures(args.extended, args.long_decode):
        cache = None
        for j in range(0, len(prompt), chunk):
            b, cache = evaluate(prompt[j:j + chunk], min(j + chunk, len(prompt)), cache, True)
        generated = []
        selected_scores = []
        for step in range(max(1, count)):
            ids = prompt + generated
            if step:
                b, cache = evaluate(ids[-1:], len(ids), cache, True)
            cached_boundary = list(boundary)
            # For 4096+128 the cached path drives generation. Rebuild its final
            # 4223-token prefix from scratch once. Short runs rebuild every step.
            cached_pred = int(b["logits"].argmax())
            last = step + 1 >= count or cached_pred in (248044, 248046)
            if name == "long-decode" and not last:
                generated.append(cached_pred)
                selected_scores.append(float(b["logits"][cached_pred]))
                continue
            a, _unused = evaluate(ids, len(ids))
            pred = int(a["logits"].argmax())
            require(pred == cached_pred, f"next ID mismatch between CPU paths at {name}/{step}")
            if count:
                generated.append(pred)
                selected_scores.append(float(b["logits"][pred]))
            filename = f"{name}-{step}.npz"
            arrays = {f"{side}_{key}": val for side, data in [("a", a), ("b", b)] for key, val in data.items()}
            np.savez(output / filename, **arrays)
            evidence["cases"].append(dict(name=name, prompt=prompt, chunk=chunk, generated=list(generated),
                                          next_id=pred, scores=list(selected_scores),
                                          file=filename, sha256=sha(output / filename),
                                          boundary_a=list(boundary), boundary_b=cached_boundary))
            if pred in (248044, 248046):
                break
        print(name, "next", pred, "generated", generated, flush=True)
    require({k: sha(root / k) for k in EXPECTED} == EXPECTED, "snapshot changed during reference")
    with (output / "reference.json").open("x", encoding="utf-8") as f:
        json.dump(evidence, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--stable-index", action="store_true")
    parser.add_argument("--long-decode", action="store_true")
    generate(parser.parse_args())
