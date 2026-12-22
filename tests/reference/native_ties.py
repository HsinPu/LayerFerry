"""Native top-k boundary control. Never replace the untouched native or stable reports."""

import argparse
import json
import runpy
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent


def resolve(scores, ids):
    """Keep native slots except where a *split* numeric tie requires a smaller ID."""
    if (
        scores.ndim != 1
        or scores.dtype != np.float32
        or ids.ndim != 1
        or ids.dtype.kind != "i"
        or not 0 < len(ids) <= len(scores)
    ):
        raise ValueError("invalid top-k layout")
    if (
        np.isnan(scores).any()
        or np.isposinf(scores).any()
        or (ids < -1).any()
        or (ids >= len(scores)).any()
    ):
        raise ValueError("invalid top-k values")
    valid = np.isfinite(scores)
    picked = ids[ids >= 0]
    if (
        len(picked) != min(len(ids), int(valid.sum()))
        or len(np.unique(picked)) != len(picked)
        or not valid[picked].all()
    ):
        raise ValueError("invalid selected set")
    result = ids.copy()
    if len(picked) == valid.sum():
        return result
    edge = scores[picked].min()
    chosen = np.zeros(len(scores), bool)
    chosen[picked] = True
    if (scores[~chosen] > edge).any():
        raise ValueError("strictly better group excluded")
    tied = np.flatnonzero(scores == edge)
    keep = tied[: np.count_nonzero(chosen[tied])]
    replace = np.flatnonzero((scores[ids] == edge) & ~np.isin(ids, keep))
    result[replace] = keep[~chosen[keep]]
    return result


class NativeControl:
    def __init__(self, original):
        self.original = original
        self.events = []
        self.start = 0
        self.calls = 0

    def __call__(self, scores, budget, **kwargs):
        if kwargs.get("deterministic") or budget != 512 or scores.ndim != 3 or scores.shape[0] != 1:
            raise ValueError("expected native Tiny selector")
        layer = (3, 7)[self.calls]
        self.calls += 1
        native = self.original(scores, budget, **kwargs)
        selected = native.clone()
        if not scores.shape[-1]:
            return selected
        for i, (row, ids) in enumerate(zip(scores[0].numpy(), native[0].numpy(), strict=True)):
            n = self.start + i + 1
            if np.isfinite(row).sum() != n // 4:
                raise ValueError(f"wrong causal mask {n}")
            fixed = resolve(row, ids)
            changed = np.flatnonzero(ids != fixed)
            if changed.size:
                old, new = ids[changed], fixed[changed]
                if not np.array_equal(row[old], row[new]):
                    raise ValueError("changed unequal scores")
                self.events.append(
                    {
                        "n": n,
                        "layer": layer,
                        "width": len(row),
                        "score": float(row[old[0]]),
                        "removed": old.tolist(),
                        "added": new.tolist(),
                    }
                )
                selected[0, i].numpy()[:] = fixed
        return selected


def run(fp, q8, out):
    check = runpy.run_path(str(HERE / "check_quant_long.py"))
    g, q, sha = check["G"], check["Q"], check["sha"]
    base = runpy.run_path(str(HERE / "generate.py"))
    torch, hf = base["torch"], base["hf"]
    sources = {
        p: sha(HERE / p)
        for p in ("generate.py", "quant.py", "quant_long.py", "check_quant_long.py", "native_ties.py")
    }
    refs = {}
    hashes = {}
    for name, selector in [("native", "native"), ("stable", "stable-index-v1")]:
        f = fp / name
        m = json.loads((f / "reference.json").read_bytes())
        if m["selector"] != selector or m["files"] != base["EXPECTED"]:
            raise ValueError("wrong FP32 reference")
        hashes["fp32-" + name] = sha(f / "reference.json")
        for n in (2052, 2053):
            file = f"length-{n}-0.npz"
            (item,) = [i for i in m["cases"] if i["file"] == file]
            if item["prompt"] != g["fixed"](n) or item["chunk"] != 512:
                raise ValueError("wrong prefix")
            refs["fp32", name, n] = (f / file, item["sha256"])
        qref = check["reference"](q8 / ("q8-" + name), selector)
        hashes["q8-" + name] = qref["digest"]
        for item in qref["meta"]["rows"]:
            n = item["n"]
            kind = item["mode"]
            if kind == "force" or (kind == "prefix" and n in (2052, 2053)):
                refs["q8", name, n] = (qref["path"] / f"{kind}-{n}.npz", item["sha256"])
    if any(
        out.resolve().is_relative_to(r.resolve())
        for r in [fp / "native", fp / "stable", q8 / "q8-native", q8 / "q8-stable"]
    ):
        raise ValueError("output inside reference")
    dest = g["fresh"](out)
    model = base["load"](q["MODEL"])
    hooks = base["Capture"](model)
    control = NativeControl(hf.select_topk_indices)
    ids = g["fixed"](4223)
    rows = []
    events = {}

    def forward(start, n, cache=None, cached=True):
        hooks.values.clear()
        control.start = start
        control.calls = 0
        pred = model(
            input_ids=torch.tensor([ids[start:n]], dtype=torch.int64),
            attention_mask=torch.ones((1, n), dtype=torch.int64),
            use_cache=cached,
            cache=cache,
            logits_to_keep=1,
        )
        if control.calls != 2 or (cached and pred.cache.get_seq_length() != n):
            raise ValueError("bad cursor")
        got = dict(hooks.values, logits=pred.logits[0, -1].numpy().copy())
        if set(got) != set(check["FIELDS"]) or got["logits"].shape != (248320,):
            raise ValueError("incomplete capture")
        for key in ("3_selected_rows", "7_selected_rows"):
            x = got[key]
            got[key] = np.sort(x[x >= 0])
        return got, pred.cache

    def compare(mode, n, side, got):
        row = {"mode": mode, "n": n, "side": side}
        for name in ("native", "stable"):
            path, digest = refs[mode, name, n]
            if sha(path) != digest:
                raise ValueError("reference changed")
            with np.load(path, allow_pickle=False) as arrays:
                target = {key: arrays[f"{side}_{key}"] for key in check["FIELDS"]}
            result = check["compare_fields"](got, target, {})
            result["same_argmax"] = bool(got["logits"].argmax() == target["logits"].argmax())
            row[name] = result
        rows.append(row)

    with torch.inference_mode(), patch.object(hf, "select_topk_indices", control):
        for mode in ("fp32", "q8"):
            if mode == "q8":
                q["install"](model, q["oracle"]()[1], torch)
            for n in (2052, 2053):
                control.events = []
                compare(mode, n, "a", forward(0, n, cached=False)[0])
                events[f"{mode}-{n}-a"] = control.events
                control.events = []
                cache = None
                for start in range(0, n, 512):
                    got, cache = forward(start, min(start + 512, n), cache)
                compare(mode, n, "b", got)
                events[f"{mode}-{n}-b"] = control.events
                print(mode, n, rows[-1]["stable"], flush=True)
        control.events = []
        cache = None
        for start in range(0, 4096, 512):
            got, cache = forward(start, start + 512, cache)
        for n in range(4096, 4224):
            if n > 4096:
                got, cache = forward(n - 1, n, cache)
            compare("q8", n, "b", got)
        events["q8-force"] = control.events
    failed = [
        (r["mode"], r["n"], r["side"])
        for r in rows
        if r["stable"]["errors"] or not r["stable"]["same_argmax"]
    ]
    native = [
        (r["mode"], r["n"], r["side"], r["native"]["first"]["field"])
        for r in rows
        if r["native"]["errors"]
    ]
    expected = [
        (m, n, s, "3_selected_rows") for m in ("fp32", "q8") for n in (2052, 2053) for s in ("a", "b")
    ] + [("q8", n, "b", "7_selected_rows") for n in (4132, 4191, 4220)]
    if any(sha(HERE / k) != v for k, v in sources.items()):
        raise ValueError("source changed")
    ok = not failed and native == expected and all(e for e in events.values())
    report = {
        "schema": "native-boundary-control-v1",
        "status": "PASS" if ok else "FAIL",
        "sources": sources,
        "references": hashes,
        "events": events,
        "rows": rows,
        "stable_failures": failed,
        "native_differences": native,
    }
    with (dest / "control.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, allow_nan=False)
    print(report["status"], len(rows), failed[:3], native[:12], sha(dest / "control.json"))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("fp", "q8", "out"):
        ap.add_argument("--" + k, type=Path, required=True)
    run(**vars(ap.parse_args()))
