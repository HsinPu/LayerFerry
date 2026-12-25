"""Read-only native top-k instrumentation. No selector or reference output is changed."""

import argparse
import hashlib
import io
import json
import runpy
from ast import literal_eval
from contextlib import ExitStack
from math import prod
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LAYERS = (3, 7)
PRECISIONS = ("fp32", "q8")
EDGE = (2051, 2052, 2053)
BUDGET, WIDTH, LAST = 512, 1056, 4223
SOURCES = ("qsa_native_trace.py", "generate.py", "quant.py", "quant_long.py")
# Paths relative to the evidence base, shared by the readers and output preflight.
INPUT_PATHS = {
    "fp32-native": "close-v0133-01/refs/native/a/native",
    "fp32-stable": "close-v0133-01/refs/stable/a/stable",
    "q8-native": "v015-y11-long-01/q8-native",
    "q8-stable": "v015-y11-long-01/q8-stable",
    "y03-native": "d14-044222/v45/y03-native",
    "native-tail": "d14-044222/v45/native-tail",
}
# The trace receipt still records only the pins of its three inputs.
PINS = {
    "fp32": (
        INPUT_PATHS["fp32-native"],
        "fcbdce6e9bb427c94c9d34b7c9155289fa9da22e35e3667916abe5db5e30acef",
    ),
    "q8": (
        INPUT_PATHS["q8-native"],
        "d1ca43570e65ea1ba46ddbc61d6f4bc41040a521e9e391c9b960d201e2310e72",
    ),
    "y03": (
        INPUT_PATHS["y03-native"],
        "570cbe93ed1dc8d483be1660cbe9b27679b1c2ace58098e0cd57904d3610558a",
    ),
}


def need(ok, why):
    if not ok:
        raise ValueError("QSA diagnostic: " + why)


def read(path, maximum):
    need(path.is_file() and not path.is_symlink(), "expected regular file: " + str(path))
    with path.open("rb") as src:
        raw = src.read(maximum + 1)
    need(len(raw) <= maximum, "file too large: " + str(path))
    return raw


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def hashes():
    return {name: sha(read(HERE / name, 128 << 10)) for name in SOURCES}


def write(path, data):
    with path.open("xb") as dest:
        dest.write(data)


def width(end):
    # Upstream allocates space for the unfinished group, which is always masked.
    return (end + 3) // 4


def describe(scores, n, end, window, prefix):
    visible, capacity = n // 4, width(end)
    need(
        2051 <= n <= end <= LAST and scores.dtype == np.dtype("<f4") and scores.shape == (capacity,),
        "score layout",
    )
    need(np.isfinite(scores[:visible]).all() and np.isneginf(scores[visible:]).all(), "causal mask")
    x = scores[:visible]
    order = np.argsort(-x, kind="stable")
    count = min(BUDGET, visible)
    picked = np.sort(order[:count])
    edge = x[order[count - 1]]
    ties = np.flatnonzero(x == edge)
    above = np.flatnonzero(x > edge)
    for selected in (window, prefix):
        need(selected.dtype.kind == "i" and selected.shape == (count,), "selected shape or dtype")
        need(
            selected[0] >= 0 and selected[-1] < visible and np.all(selected[1:] > selected[:-1]),
            "invalid selected groups",
        )
        need(
            np.isin(above, selected).all() and np.all(x[selected] >= edge),
            "strictly better group dropped",
        )
    return {
        "width": capacity,
        "groups": visible,
        "cutoff_bits": int(edge.view("<u4")),
        "next_bits": int(x[order[count]].view("<u4")) if visible > count else None,
        "split_tie": len(above) + len(ties) > count and len(above) < count,
        "ties": ties.tolist(),
        "window_only": np.setdiff1d(window, prefix, assume_unique=True).tolist(),
        "prefix_only": np.setdiff1d(prefix, window, assume_unique=True).tolist(),
        "native_only": np.setdiff1d(window, picked, assume_unique=True).tolist(),
        "stable_only": np.setdiff1d(picked, window, assume_unique=True).tolist(),
    }


def expected():
    for plan in ("cold", "end"):
        for n in EDGE:
            yield plan, n, n
    for n in range(EDGE[0], LAST + 1):
        yield "long", n, ((n + 511) // 512) * 512 if n <= 4096 else n


def group_set(rows, n):
    rows = np.sort(rows[rows >= 0])
    count = min(n // 4, BUDGET)
    blocks = rows[: count * 4].reshape(-1, 4)
    need(
        len(rows) == count * 4 + n % 4
        and np.all(blocks[:, 0] % 4 == 0)
        and np.array_equal(blocks, blocks[:, :1] + np.arange(4))
        and np.array_equal(rows[count * 4 :], np.arange(n - n % 4, n)),
        "reference row expansion",
    )
    return blocks[:, 0] // 4


def anchors(base, mode):
    folder, pin = PINS[mode]
    root = base / folder
    blob = read(root / "reference.json", 1 << 20)
    need(sha(blob) == pin, "unsealed " + mode)
    manifest = json.loads(blob)
    is_fp = mode == "fp32"
    items = {
        (x["file"] if is_fp else (x["mode"], x["n"])): x["sha256"]
        for x in manifest["cases" if is_fp else "rows"]
    }
    targets = {}

    def take(path, checksum, queries):
        blob = read(path, 16 << 20)
        need(sha(blob) == checksum, "changed upstream tensor " + path.name)
        with np.load(io.BytesIO(blob), allow_pickle=False) as frame:
            for plan, n, side in queries:
                for layer in LAYERS:
                    targets[plan, n, layer] = group_set(frame[side + f"{layer}_selected_rows"], n)

    for n in EDGE:
        name = f"length-{n}-0.npz" if is_fp else f"prefix-{n}.npz"
        take(
            root / name, items[name if is_fp else ("prefix", n)], [("cold", n, "a_"), ("end", n, "b_")]
        )
    if is_fp:
        folder, pin = PINS["y03"]
        path = base / folder
        blob = read(path / "qualification.json", 256 << 10)
        need(sha(blob) == pin, "changed Y03 qualification")
        proof = json.loads(blob)
        need(
            proof["status"] == "FAIL" and (proof["first"]["n"], proof["first"]["end"]) == (2052, 2560),
            "wrong Y03 observation",
        )
        name = "first-difference.npz"
        take(path / name, proof["artifacts"][name]["sha256"], [("long", 2052, "")])
    else:
        for n in range(4096, LAST + 1):
            take(root / f"force-{n}.npz", items["force", n], [("long", n, "b_")])
    return targets


def load_capture(raw):
    """Decode only the fixed, plain little-endian arrays emitted by capture()."""
    size = sum(1 for _ in expected())
    layouts = {
        "scores": ((size, len(LAYERS), WIDTH), "<f4"),
        "window": ((size, len(LAYERS), BUDGET), "<i2"),
        "prefix": ((size, len(LAYERS), BUDGET), "<i2"),
    }
    need(len(raw) <= (32 << 20), "archive bytes")
    with ZipFile(io.BytesIO(raw)) as archive, ExitStack() as opened:
        info = archive.infolist()
        need(
            len(info) == len(layouts)
            and {i.filename for i in info} == {x + ".npy" for x in layouts}
            and sum(i.file_size for i in info) <= (32 << 20),
            "archive layout",
        )
        members = {}
        for item in info:
            name = item.filename
            key = name[:-4]
            shape, descriptor = layouts[key]
            source = opened.enter_context(archive.open(item))
            v1 = source.read(10)
            need(len(v1) == 10 and v1[:8] == b"\x93NUMPY\x01\x00", "NPY version: " + name)
            length = int.from_bytes(v1[8:], "little")
            need(0 < length <= 512, "NPY header length: " + name)
            header = source.read(length)
            need(len(header) == length and header.endswith(b"\n"), "NPY header: " + name)
            try:
                meta = literal_eval(header.decode("ascii").strip())
            except (ValueError, SyntaxError, UnicodeError) as exc:
                raise ValueError("QSA diagnostic: NPY header: " + name) from exc
            need(
                type(meta) is dict
                and meta.keys() == {"descr", "fortran_order", "shape"}
                and meta["descr"] == descriptor
                and meta["fortran_order"] is False
                and type(meta["shape"]) is tuple
                and all(type(dim) is int for dim in meta["shape"])
                and meta["shape"] == shape,
                "NPY layout: " + name,
            )
            dtype = np.dtype(descriptor)
            payload = prod(shape) * dtype.itemsize
            need(source.tell() + payload == item.file_size, "NPY member length: " + name)
            members[key] = (source, shape, dtype, payload)
        # Validate all members before reading or viewing any tensor payload.
        arrays = {}
        for key, (source, shape, dtype, payload) in members.items():
            raw_values = source.read(payload + 1)
            need(len(raw_values) == payload, "NPY payload length: " + key)
            arrays[key] = np.frombuffer(raw_values, dtype=dtype).reshape(shape)
    return arrays


def arrays(mode, raw, targets):
    capture = load_capture(raw)
    score, win, pre = (capture[k] for k in ("scores", "window", "prefix"))
    counts = {"rows": 0, "split_ties": 0, "width_changes": 0, "native_changes": 0, "anchors": 0}
    details, first, cutoff_scores = {}, {}, {}
    for i, (plan, n, end) in enumerate(expected()):
        count = min(BUDGET, n // 4)
        for slot, layer in enumerate(LAYERS):
            key = (plan, n, layer)
            row = score[i, slot]
            need(
                np.isneginf(row[width(end) :]).all()
                and (win[i, slot, count:] == -1).all()
                and (pre[i, slot, count:] == -1).all(),
                "capture padding",
            )
            chosen = win[i, slot, :count]
            d = describe(row[: width(end)], n, end, chosen, pre[i, slot, :count])
            if key in targets:
                need(np.array_equal(chosen, targets[key]), f"archived {mode} divergence {key}")
                counts["anchors"] += 1
            counts["rows"] += 1
            counts["split_ties"] += d["split_tie"]
            for flag, field in (("width_changes", "window_only"), ("native_changes", "native_only")):
                if d[field]:
                    counts[flag] += 1
                    first.setdefault(flag, dict(plan=plan, n=n, layer=layer, **d))
            if n in EDGE or n in (4096, 4132, 4191, 4220, LAST):
                details[f"{plan}-{n}-{layer}"] = d
                if n in EDGE:
                    cutoff_scores[key] = row[: n // 4]
    need(counts["anchors"] == len(targets), "missing archived rows")
    crossed = {}
    for n in EDGE:
        for layer in LAYERS:
            a = cutoff_scores["cold", n, layer]
            b = cutoff_scores["long", n, layer]
            crossed[f"{n}-{layer}"] = {
                "equal_bits": int(np.count_nonzero(a.view("<u4") == b.view("<u4"))),
                "max_abs": float(np.max(np.abs(a - b))),
            }
    return {"counts": counts, "first": first, "boundaries": details, "cold_vs_interior": crossed}


def audit(base, out, *, seal=None):
    """Return the validated report and the digest of the same receipt bytes."""
    raw_receipt = read(out / "qsa-trace.json", 512 << 10)
    digest = sha(raw_receipt)
    if seal is not None:
        need(digest == seal, "trace seal")
    receipt = json.loads(raw_receipt)
    need(
        receipt["sources"] == hashes() and receipt["refs"] == {k: v[1] for k, v in PINS.items()},
        "source changed",
    )
    need(
        receipt["environment"]
        == {
            "torch": "2.14.0+cu126",
            "numpy": "2.5.3",
            "transformers": "5.28.0.dev0",
            "threads": 1,
            "device": "cpu",
        },
        "capture environment",
    )
    need(
        receipt["schema"] == "lf-qsa-native-trace-v1" and set(receipt["files"]) == set(PRECISIONS),
        "capture schema",
    )
    for mode in PRECISIONS:
        raw = read(out / (mode + ".npz"), 32 << 20)
        need(sha(raw) == receipt["files"][mode]["sha256"], "capture changed")
        need(
            arrays(mode, raw, anchors(base, mode)) == receipt["files"][mode]["replay"],
            "capture summary changed",
        )
    return receipt, digest


def check(base, out, *, seal=None):
    receipt, _ = audit(base, out, seal=seal)
    return receipt


def capture(model, t, ids, orig, hf):
    ledger = list(expected())
    index = {(plan, n): i for i, (plan, n, _) in enumerate(ledger)}
    s = np.full((len(ledger), 2, WIDTH), -np.inf, dtype="<f4")
    w = np.full((len(ledger), 2, BUDGET), -1, dtype="<i2")
    p = w.copy()
    recorded = set()
    current = None
    calls = 0

    def observe(scores, budget, **kw):
        nonlocal calls
        plan, start, end = current
        selected = orig(scores, budget, **kw)
        need(
            calls < 2
            and budget == BUDGET
            and not kw.get("deterministic")
            and scores.device.type == "cpu"
            and scores.dtype == t.float32
            and tuple(scores.shape) == (1, end - start, width(end)),
            f"selector invocation: {plan} {start}:{end}, slot {calls}, {scores.shape}",
        )
        slot = calls
        calls += 1
        for n in range(max(start + 1, EDGE[0]), end + 1):
            i = index.get((plan, n))
            if i is None or ledger[i][2] != end:
                continue
            loc = n - start - 1
            seen = selected[0, loc].numpy()
            row = scores[0, loc]
            same_row = row[: n // 4].contiguous()[None, None]
            pre = np.sort(orig(same_row, budget)[0, 0].numpy())
            seen = np.sort(seen[seen >= 0])
            need(len(seen) == len(pre) == min(n // 4, BUDGET), "capture count")
            need((i, slot) not in recorded, "duplicate capture")
            recorded.add((i, slot))
            s[i, slot, : len(row)] = row.numpy()
            w[i, slot, : len(seen)] = seen
            p[i, slot, : len(pre)] = pre
        return selected

    def forward(plan, start, end, cache=None, cached=True):
        nonlocal current, calls
        current, calls = (plan, start, end), 0
        y = model(
            input_ids=ids[:, start:end],
            attention_mask=t.ones((1, end), dtype=t.long),
            cache=cache,
            use_cache=cached,
            logits_to_keep=1,
        )
        need(
            calls == 2 and (not cached or y.cache.get_seq_length() == end),
            "selector coverage or cursor",
        )
        return y.cache

    with t.inference_mode(), patch.object(hf, "select_topk_indices", observe):
        for n in EDGE:
            forward("cold", 0, n, cached=False)
            cache = None
            for start in range(0, n, 512):
                cache = forward("end", start, min(start + 512, n), cache)
        cache = None
        for start in range(0, 4096, 512):
            cache = forward("long", start, start + 512, cache)
        for end in range(4097, LAST + 1):
            cache = forward("long", end - 1, end, cache)
    need(len(recorded) == 2 * len(ledger), "incomplete capture")
    return s, w, p


def check_output(base, out):
    """Return a canonical, unused destination outside the checkout and sealed inputs."""
    need(out.is_absolute(), "use fresh external output")
    resolved = out.resolve()
    need(not resolved.is_relative_to(ROOT), "use fresh external output")
    # A pinned leaf can resolve outside its enclosing batch through an alias.
    leaves = tuple(INPUT_PATHS.values())
    batches = dict.fromkeys(path.partition("/")[0] for path in leaves)
    need(
        not any(resolved.is_relative_to((base / path).resolve()) for path in (*batches, *leaves)),
        "output in reference",
    )
    # An existing leaf (even a dangling link) must not become a fresh output by resolving it.
    for path in (out, resolved):
        try:
            path.lstat()
        except FileNotFoundError:
            continue
        raise FileExistsError("output already exists: " + str(path))
    return resolved


def trace(base, out):
    out = check_output(base, out)
    out.mkdir()
    start_sources = hashes()
    g = runpy.run_path(str(HERE / "generate.py"))
    q = runpy.run_path(str(HERE / "quant.py"))
    t, hf = g["torch"], g["hf"]
    model = g["load"](ROOT / "models/Tiny-Qwen4")
    ids = t.tensor([[(17 * i + 42) % 8192 for i in range(LAST)]], dtype=t.long)
    orig = hf.select_topk_indices
    result = {}
    for mode in PRECISIONS:
        if mode == "q8":
            with t.inference_mode():
                q["install"](model, q["oracle"]()[1], t)
        s, w, p = capture(model, t, ids, orig, hf)
        with (out / (mode + ".npz")).open("xb") as f:
            np.savez(f, scores=s, window=w, prefix=p)
        raw = read(out / (mode + ".npz"), 32 << 20)
        result[mode] = {"sha256": sha(raw), "replay": arrays(mode, raw, anchors(base, mode))}
        print(mode, result[mode]["replay"]["counts"], flush=True)
    need(hashes() == start_sources, "source changed during capture")
    env = {
        "torch": str(t.__version__),
        "numpy": np.__version__,
        "transformers": g["transformers"].__version__,
        "threads": t.get_num_threads(),
        "device": str(ids.device),
    }
    write(
        out / "qsa-trace.json",
        encode(
            {
                "schema": "lf-qsa-native-trace-v1",
                "sources": start_sources,
                "files": result,
                "refs": {k: v[1] for k, v in PINS.items()},
                "environment": env,
            }
        ),
    )
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("base", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--audit", action="store_true")
    args = ap.parse_args()
    out = args.out
    if not args.audit:
        out = trace(args.base, out)
    report, digest = audit(args.base, out)
    print(
        "REPLAY",
        {m: v["replay"]["counts"] for m, v in report["files"].items()},
        digest,
    )
