"""CPU only: export real upstream compression tails and reference groups."""

import hashlib
import json
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
POINTS = (4, 5, 6, 7, 255, 2051)
ENDS = (8, 8, 9, 8, 256, 2052)


def require(ok, reason):
    if not ok:
        raise ValueError("Z07 native " + reason)


def export(stable):
    g = runpy.run_path(str(HERE / "generate.py"))
    torch = g["torch"]
    model = g["load"](ROOT / "models/Tiny-Qwen4")
    ids = [(42 + 17 * i) % 8192 for i in range(2052)]
    hooks = g["Capture"](model)
    hf = g["hf"]
    original = hf.select_topk_indices

    def select(scores, budget, **kw):
        kw["deterministic"] = True
        return original(scores, budget, **kw)

    if stable:
        hf.select_topk_indices = select
    result = []
    with torch.inference_mode():
        cache = None
        cursor = 0
        for target in (4, 5, 6, 7, 8, 9, 255, 256, 2051, 2052):
            while cursor < target:
                end = min(cursor + 512, target)
                cache = model(
                    input_ids=torch.tensor([ids[cursor:end]], dtype=torch.int64),
                    attention_mask=torch.ones((1, end), dtype=torch.int64),
                    cache=cache,
                    use_cache=True,
                    logits_to_keep=1,
                ).cache
                cursor = end
            require(int(cache.get_seq_length()) == target, "position")
            layers = []
            for i in (3, 7):
                t = cache.get_compression_tail(i)
                require(
                    t is not None
                    and t.shape == (1, 4, 160)
                    and t.dtype == torch.float32
                    and not t[0, target % 4 :].count_nonzero().item(),
                    "padding",
                )
                group = cache.layers[i].compressed_states["indexer"][0, target // 4 - 1]
                layers.append(
                    {
                        "layer": i,
                        "tail": t[0].tolist(),
                        "group": group.flatten().tolist(),
                        "selected": hooks.values[f"{i}_selected_rows"].flatten().tolist(),
                    }
                )
            result.append({"n": target, "layers": layers})
    hf.select_topk_indices = original
    return result


def packet(rows):
    import struct

    positions = {r["n"]: r["layers"] for r in rows}
    buf = bytearray(b"LFZ07V1:" + struct.pack("<IIII", 128, 16, 10000000, 0x030302) + b"FP32")
    for n in POINTS:
        for item in positions[n]:
            buf.extend(struct.pack("<III", n, item["layer"], n % 4))
            buf.extend(np.asarray(item["tail"], dtype="<f4").tobytes())
    return bytes(buf)


PINS = {
    "native": "8387a80f01cb2b59f30880a2f8d4cb0013027da355a41f50c8508cd1e819f460",
    "stable": "cc3686000c3bfcbed7a3507da9044d86dc942a51a208236d9b8e3e98a6ae3b31",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def send(exe, data):
    return subprocess.run(
        [exe, "lab", "z07", "native"],
        input=data,
        capture_output=True,
        timeout=120,
        check=False,
        cwd=ROOT,
    )


def sources(folder):
    results = {}
    for mode, pin in PINS.items():
        data = (folder / (mode + ".json")).read_bytes()
        require(digest(data) == pin, "upstream drift " + mode)
        results[mode] = json.loads(data)
    require(packet(results["native"]) == packet(results["stable"]), "different pre-cutoff inputs")
    return results


def run(exe, folder):
    folder.mkdir()
    for mode in PINS:
        with (folder / (mode + ".json")).open("xb") as f:
            subprocess.run(
                [sys.executable, "-I", "-X", "utf8", __file__, mode], stdout=f, timeout=160, check=True
            )
    data = packet(sources(folder)["native"])
    controls = []
    for case, offset in [
        ("base", 16),
        ("axes", 20),
        ("precision", 24),
        ("layer", 32),
        ("padding", 43),
        ("key", 28 + 5144 + 15),
        ("angle", 28 + 5144 + 12 + 512 + 3),
    ]:
        bad = bytearray(data)
        bad[offset] ^= 64
        proc = send(exe, bad)
        require(
            proc.returncode == 2 and not proc.stdout and json.loads(proc.stderr)["argument"] == "stdin",
            case,
        )
        controls.append(case)
    proc = send(exe, data)
    require(proc.returncode == 0 and not proc.stderr, "import " + str(proc.stderr[:180]))
    with (folder / "candidate.json").open("xb") as f:
        f.write(proc.stdout)
    with (folder / "controls.json").open("x") as f:
        json.dump(controls, f)


def verify(folder, p):
    references = sources(folder)
    data = packet(references["native"])
    c = json.loads((folder / "candidate.json").read_bytes())
    require(c["model"] == p["expected_model_id"] and c["pin"] == digest(data), "identity")
    require(
        json.loads((folder / "controls.json").read_bytes())
        == ["base", "axes", "precision", "layer", "padding", "key", "angle"],
        "negative coverage",
    )
    results = {}
    peak = 0.0
    for mode, rows in references.items():
        errors = []
        seen = 0
        for event, start, end in zip(c["events"], POINTS, ENDS, strict=True):
            require(
                (event["start"], event["end"], event["cancel"]) == (start, end, "USER_CANCELLED"),
                "cancel",
            )
            target = next(x["layers"] for x in rows if x["n"] == end)
            for layer, actual, expected in zip((3, 7), event["layers"], target, strict=True):
                require(
                    actual["layer"] == expected["layer"] == layer
                    and actual["positions"] == list(range(end - end % 4, end)),
                    "positions",
                )
                got = np.asarray(actual["group"])
                want = np.asarray(expected["group"])
                clean = np.asarray(actual["clean"])
                require(
                    got.shape == clean.shape == want.shape == (128,)
                    and np.isfinite(got).all()
                    and np.all(abs(got - clean) <= 1e-5 + 1e-5 * abs(clean)),
                    "resume drift",
                )
                peak = max(peak, float(abs(got - clean).max()))
                selected = sorted(i for i in expected["selected"] if i >= 0)
                if actual["selected"] != selected:
                    errors.append(
                        [
                            end,
                            layer,
                            "selected",
                            sorted(set(actual["selected"]) - set(selected)),
                            sorted(set(selected) - set(actual["selected"])),
                        ]
                    )
                delta = abs(got - want)
                bad = np.flatnonzero(delta > 1e-5 + 1e-5 * abs(want))
                if len(bad):
                    errors.append([end, layer, "group", int(bad[0]), float(delta.max())])
                seen += 1
        results[mode] = {"status": "FAIL" if errors else "PASS", "checks": seen, "errors": errors}
    return {
        "selectors": results,
        "controls": 7,
        "cancelled": len(c["events"]),
        "resume_max_abs": peak,
        "status": "FAIL" if any(x["errors"] for x in results.values()) else "PASS",
    }


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] in PINS:
        sys.stdout.buffer.write(json.dumps(export(sys.argv[1] == "stable"), allow_nan=False).encode())
    else:
        run(*map(Path, sys.argv[1:]))
