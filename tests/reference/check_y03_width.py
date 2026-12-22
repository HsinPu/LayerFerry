"""Replay the rejected native M=2052 sample, varying *only* the masked suffix of top-k."""

import argparse
import json
import runpy
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np

Q = runpy.run_path(str(Path(__file__).with_name("qualify_y03.py")))
Y, R, Z, W = (Q[k] for k in ("Y", "R", "Z", "W"))


def measure(engine, cold, wide):
    t = engine.t
    if (
        cold.shape != (513,)
        or wide.shape != (640,)
        or cold.dtype != t.float32
        or wide.dtype != t.float32
        or not t.isfinite(cold).all()
        or not t.isfinite(wide[:513]).all()
        or not t.isneginf(wide[513:]).all()
    ):
        raise ValueError("expected 513 visible and 127 masked groups")
    padded = t.cat((cold, wide[513:]))
    trimmed = wide[:513].contiguous()

    def omitted(row, stable=False):
        indices = engine.hf.select_topk_indices(row[None, None, :], 512, deterministic=stable)
        chosen = set(indices.flatten().tolist())
        if len(chosen) != 512 or not chosen.issubset(range(513)):
            raise ValueError("invalid selection")
        return sorted(set(range(513)) - chosen)

    return {
        "widths": [len(cold), len(wide)],
        "cold": omitted(cold),
        "interior": omitted(wide),
        "cold_padded": omitted(padded),
        "interior_trimmed": omitted(trimmed),
        "cold_stable": omitted(cold, True),
        "padded_stable": omitted(padded, True),
        "interior_stable": omitted(wide, True),
        "interior_trimmed_stable": omitted(trimmed, True),
        "same_scores": t.equal(cold, trimmed),
        "max_score_change": float((cold - trimmed).abs().max()),
        "ties_at_zero": int((cold == 0).sum()),
    }


def probe(folder, digest, out):
    if out.resolve().is_relative_to(folder.resolve()):
        raise ValueError("separate the diagnostic from the failed proof")
    raw = Z["read_bounded"](folder / "qualification.json", 256 << 10)
    proof = json.loads(raw)
    if (
        W["digest"](raw) != digest
        or proof["scripts"] != Q["scripts"]()
        or proof["status"] != "FAIL"
        or proof["selector"] != "native"
        or proof["case"] != "long"
        or proof["first"]["kind"] != "original"
        or proof["first"]["n"] != 2052
    ):
        raise ValueError("expected a sealed native failure at the interior M=2052 row")
    writer = W["Writer"](out, "long")
    observed = {2052: [], 2560: []}
    layers = {}
    with closing(Y["Observer"](stable=False)) as engine:
        selector = engine.hf.select_topk_indices

        def record(scores, budget, **kw):
            indices = selector(scores, budget, **kw)
            if engine.start < 2052 <= engine.end:
                row = 2051 - engine.start
                observed[engine.end].append((scores[0, row].clone(), indices[0, row].clone()))
            return indices

        with patch.object(engine.hf, "select_topk_indices", record):
            # No cold-state hooks in this independent control. Require bitwise output reproduction.
            a, _ = engine.step(0, 2052, None, (2052,), cold=True)
            cache = None
            for start, end, points in Q["schedule"]("long")[:5]:
                b, cache = engine.step(start, end, cache, points)
        for name, rows in (("a-2052.npz", a), ("first-difference.npz", b)):
            target = Q["read_tensor"](
                folder / name, proof["artifacts"][name]["sha256"], writer.plan["archive_bytes"]
            )
            if not all(np.array_equal(x, target[k]) for k, x in rows[2052].items()):
                raise ValueError("cannot reproduce archived observation")
        for i, layer in enumerate(Y["INDEXED"]):
            cold, chosen = observed[2052][i]
            wide, chosen_wide = observed[2560][i]
            result = measure(engine, cold, wide)
            for key, selected in (("cold", chosen), ("interior", chosen_wide)):
                if result[key] != sorted(set(range(513)) - set(selected.tolist())):
                    raise ValueError("selector replay mismatch")
            layers[str(layer)] = result
    arrays = {
        f"{n}_{i}_{key}": tensor.cpu().numpy()
        for n, pairs in observed.items()
        for i, values in zip(Y["INDEXED"], pairs, strict=True)
        for key, tensor in zip(("scores", "selected"), values, strict=True)
    }
    writer.publish("indexers.npz", Z["archive"](arrays), 128 << 10)
    report = {
        "qualification": digest,
        "script": R["sha"](Path(__file__)),
        "layers": layers,
        "scores": writer.files["indexers.npz"]["sha256"],
        "selector": proof["selector"],
        "torch": engine.t.__version__,
    }
    writer.publish("report.json", W["encode"](report), 64 << 10, terminal=True)
    return layers


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qualification", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(probe(args.qualification, args.sha256, args.out))
