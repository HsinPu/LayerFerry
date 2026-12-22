"""Z06: build a CPU B reference from the pinned Tiny inputs before starting Rust."""

import argparse
import hashlib
import json
import runpy
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODEL = ROOT / "models/Tiny-Qwen4"
PROBES = (256, 257, 2051, 2052)
SAMPLES = (*PROBES, 4096, 4223)


def fixed(n):
    return [(17 * i + 42) % 8192 for i in range(n)]


def points(mode):
    if mode == "short":
        return [("short", n) for n in range(1, 40)]
    if mode != "long":
        raise ValueError("unknown case")
    return [("probe", n) for n in PROBES] + [
        ("main", n) for n in (*range(512, 4097, 512), *range(4097, 4224))
    ]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shapes(n):
    if not 1 <= n <= 4223:
        raise ValueError("invalid prefix")
    return {
        "gdn_memory": (6, 8, 32, 32),
        "gdn_conv": (6, 3, 512),
        "ple_conv": (9, 32),
        "qsa_keys": (2, n, 128),
        "qsa_values": (2, n, 128),
        "qsa_groups": (2, n // 4, 128),
        "qsa_tail": (2, n % 4, 128),
        "ple_recent": (2,),
        "qsa_positions": (2, n % 4),
    }


INTEGERS = ("ple_recent", "qsa_positions")
APPEND = ("qsa_keys", "qsa_values", "qsa_groups")


def state(cache, n):
    # Canonical order is chronological except PLE IDs, which are newest first.
    linear = (0, 1, 2, 4, 5, 6)
    layers = (3, 7)

    def stack(items):
        return np.stack([x.cpu().numpy() for x in items])

    def kv(name):
        return stack(getattr(cache.layers[i], name)[0].transpose(0, 1).reshape(n, 128) for i in layers)

    groups = [cache.layers[i].compressed_states["indexer"] for i in layers]
    tails = [cache.get_compression_tail(i) for i in layers]
    # The upstream unfinished pool is masked. Keep the raw keys, not the padded mean.
    if any(x.shape[1] < n // 4 for x in groups) or any(
        x is None or x.shape != (1, 4, 160) or x[0, n % 4 :].count_nonzero().item() for x in tails
    ):
        raise ValueError("invalid compressed group count or tail padding")
    values = {
        "gdn_memory": stack(cache.get_recurrent_state(i, state_idx=0)[0] for i in linear),
        "gdn_conv": stack(cache.get_conv_state(i, state_idx=0)[0, :, -3:].T for i in linear),
        "ple_conv": cache.get_conv_state(1, state_idx=1)[0].T.cpu().numpy().copy(),
        "qsa_keys": kv("keys"),
        "qsa_values": kv("values"),
        "qsa_groups": stack(x[0, : n // 4] for x in groups),
        "qsa_tail": stack(x[0, : n % 4, :128] for x in tails),
        "ple_recent": cache.get_conv_state(1, state_idx=2)[0].flip(0).cpu().numpy().astype("<i8"),
        "qsa_positions": np.tile(np.arange(n - n % 4, n, dtype="<i8"), (2, 1)),
    }
    for key, shape in shapes(n).items():
        x = values[key]
        if x.shape != shape or x.dtype != (np.int64 if key in INTEGERS else np.float32):
            raise ValueError(f"invalid cache {key} at {n}: {x.shape}/{x.dtype}")
    return values


def state_digest(data, n):
    # Bind the complete logical cache, not just the short segment that was written.
    h = hashlib.sha256(b"LF-Z06-logical-v1" + n.to_bytes(4, "little"))
    for key, shape in shapes(n).items():
        value = data[key]
        dtype = "<i8" if key in INTEGERS else "<f4"
        if value.shape != shape or value.dtype != dtype or not np.isfinite(value).all():
            raise ValueError(f"invalid state {key} at {n}")
        h.update(np.ascontiguousarray(value).tobytes())
    return h.hexdigest()


def delta(data, start):
    result = data.copy()
    for k in APPEND:
        offset = start // 4 if k == "qsa_groups" else start
        result[k] = data[k][:, offset:]
    return result


def restore(part, previous, n, start, expected):
    result = part.copy()
    if start:
        if previous is None:
            raise ValueError("missing prefix")
        for k in APPEND:
            if previous[k].shape != shapes(start)[k] or part[k].dtype != "<f4":
                raise ValueError("wrong prefix shape or type")
            result[k] = np.concatenate((previous[k], part[k]), axis=1)
    if state_digest(result, n) != expected:
        raise ValueError(f"state digest mismatch at {n}")
    return result


def segment_limit(kind):
    return {"short": 2, "probe": 6, "main": 3}[kind] << 20


def generate(out, mode, stable):
    import shutil

    if not out.is_absolute() or out.resolve().is_relative_to(ROOT) or out.exists():
        raise ValueError("use a fresh absolute reference directory outside the checkout")
    plan = points(mode)
    package_cap = (256 << 10) + sum(segment_limit(kind) for kind, _ in plan)
    if package_cap > 2 << 30 or shutil.disk_usage(out.parent).free < package_cap:
        raise ValueError("insufficient space for the separate reference package")
    g = runpy.run_path(str(HERE / "generate.py"))
    torch, hf = g["torch"], g["hf"]
    model = g["load"](MODEL)
    hooks = g["Capture"](model)
    selector = hf.select_topk_indices

    def select(scores, budget, **kw):
        kw["deterministic"] = True
        return selector(scores, budget, **kw)

    out.mkdir()
    ids = fixed(4224 if mode == "long" else 40)
    rows = []
    if stable:
        hf.select_topk_indices = select
    try:
        with torch.inference_mode():
            cache, cursor, previous = None, 0, None
            for kind, n in plan:
                if kind == "probe" or (kind == "main" and n == 512):
                    cache, cursor = None, 0
                base = cursor if kind == "main" else 0
                while cursor < n:
                    end = min(n, cursor + 512)
                    hooks.values.clear()
                    result = model(
                        input_ids=torch.tensor([ids[cursor:end]], dtype=torch.int64),
                        attention_mask=torch.ones((1, end), dtype=torch.int64),
                        cache=cache,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    cache, cursor = result.cache, end
                if cache is None or int(cache.get_seq_length()) != n or len(hooks.values) != 60:
                    raise ValueError(f"cache or trace at {n}")
                scores = result.logits[0, -1].cpu().numpy().copy()
                values = dict(hooks.values, logits=scores, **state(cache, n))
                if scores.shape != (248320,) or not all(np.isfinite(x).all() for x in values.values()):
                    raise ValueError("invalid B values")
                path = out / f"{kind}-{n}.npz"
                with path.open("xb") as f:
                    np.savez(f, **delta(values, base))
                if path.stat().st_size > segment_limit(kind):
                    raise ValueError("reference archive too large")
                fingerprint = state_digest(values, n)
                with np.load(path, allow_pickle=False) as check:
                    rebuilt = restore({k: check[k] for k in shapes(n)}, previous, n, base, fingerprint)
                previous = {k: rebuilt[k] for k in APPEND} if kind == "main" else None
                rows.append(
                    {
                        "kind": kind,
                        "n": n,
                        "start": base,
                        "sha256": sha(path),
                        "argmax": int(scores.argmax()),
                        "state_sha256": fingerprint,
                    }
                )
    finally:
        hf.select_topk_indices = selector
    if g["EXPECTED"] != {f: sha(MODEL / f) for f in g["EXPECTED"]}:
        raise ValueError("model changed")
    manifest = {
        "case": mode,
        "state_schema": "logical-v1",
        "package_cap": package_cap,
        "selector": "stable-index-v1" if stable else "native",
        "chunk": 1 if mode == "short" else 512,
        "input_ids": ids,
        "files": g["EXPECTED"],
        "modeling": g["MODELING"],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "transformers": g["transformers"].__version__,
        "cpu_threads": torch.get_num_threads(),
        "rows": rows,
        "scripts": {f: sha(HERE / f) for f in ("generate.py", "retention_ref.py")},
    }
    encoded = json.dumps(manifest, allow_nan=False).encode()
    if len(encoded) > 256 << 10:
        raise ValueError("reference manifest too large")
    with (out / "reference.json").open("xb") as f:
        f.write(encoded)
    print(mode, manifest["selector"], len(rows), sha(out / "reference.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", choices=("short", "long"), required=True)
    parser.add_argument("--stable-index", action="store_true")
    args = parser.parse_args()
    generate(args.out, args.case, args.stable_index)
