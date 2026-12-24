"""Audit the eight-step CUDA-only loop with no trace injection."""

import io
import json
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np

G = runpy.run_path(str(Path(__file__).with_name("check_cuda_graph.py")))
require, sha = G["require"], G["sha"]
PINS = {
    "native": "fcbdce6e9bb427c94c9d34b7c9155289fa9da22e35e3667916abe5db5e30acef",
    "stable": "6e536ccc53afdf686653bf0b39f11b388c0518d20a5c1b9aab47a21082d3e7cd",
}
PRIOR = "0b4647ee634abb551664f5f8d425bcf90b91bc9f72fffcb94aab738d7c3aeaef"


def load(base):
    G["load"](base)
    old = (base / "v028d3-f46e153e/graph/report.json").read_bytes()
    require(sha(old) == PRIOR, "single step evidence")
    refs = {}
    for mode, pin in PINS.items():
        src = base / "close-v0133-01/refs" / mode / "a" / mode
        raw = (src / "reference.json").read_bytes()
        require(sha(raw) == pin, "reference manifest")
        steps = []
        for c in json.loads(raw)["cases"]:
            if c["name"] != "greedy-one":
                continue
            i = len(steps)
            require(
                c["prompt"] == [42]
                and c["file"] == f"greedy-one-{i}.npz"
                and c["generated"] == [x[0]["next_id"] for x in steps] + [c["next_id"]],
                "changed prefix",
            )
            raw = (src / c["file"]).read_bytes()
            require(sha(raw) == c["sha256"], "reference tensor")
            with np.load(io.BytesIO(raw), allow_pickle=False) as f:
                steps.append((c, {k: f[k] for k in f.files}))
        require(len(steps) == 8, "incomplete oracle")
        refs[mode] = steps
    return refs


def check_steps(info, action):
    require(
        info["steps"] == 8
        and info["position"] == 8
        and info["layers"] == 8
        and info["input"] == 42
        and info["feedback"] == "device"
        and info["fallback"] is False,
        "decode scope",
    )
    require(
        info["retry_at"] == (4 if action == "graph-eight-retry" else None)
        and info["rollback"] is (action == "graph-eight-retry"),
        "retry",
    )
    ids = info["generated"]
    require(
        len(ids) == 8
        and all(type(x) is int and 0 <= x < 248320 and x not in (248044, 248046) for x in ids),
        "invalid generation",
    )
    require(
        info["consumed"] == [42] + ids[:-1] and info["id"] == ids[-1] and info["reason"] == "limit",
        "feedback",
    )
    require(
        len(info["states"]) == len(set(info["states"])) == 8 and info["state"] == info["states"][-1],
        "state progression",
    )
    for pin in info["states"]:
        G["state_pin"](pin)


def main(exe, base, out):
    require(out.is_absolute() and not out.resolve().is_relative_to(G["ROOT"]), "external evidence")
    out.mkdir()
    refs = load(base)
    pin = sha(exe.read_bytes())

    def run(*args):
        return subprocess.run(
            [exe, *args],
            cwd=G["ROOT"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=150,
            check=True,
        ).stdout

    ids = [d["id"] for d in json.loads(run("list"))["devices"] if d["cc"] == [7, 5]]
    require(len(ids) == len(set(ids)) == 2, "devices")
    size = sum(sum(G["layout"](n).values()) * 4 for n in range(1, 9))
    first = None
    reports = []
    for gpu in ids:
        for action in ("graph-eight", "graph-eight-retry"):
            raw = run(action, gpu)
            require(len(raw) > size, "partial")
            receipt = json.loads(raw[size:])
            info = receipt["result"]
            require(
                receipt["version"] == G["VERSION"]
                and receipt["device"] == gpu
                and receipt["action"] == action
                and receipt["context_released"] is True,
                "identity",
            )
            check_steps(info, action)
            pair = (sha(raw[:size]), info["states"], G["state_pin"](info["cubin"]))
            first = first or pair
            require(pair == first and info["trace"] == pair[0], "changed trace or state")
            offset = 0
            rows = []
            order = []
            for i, token in enumerate(info["generated"]):
                actual = {}
                for key, n in G["layout"](i + 1).items():
                    actual[key] = np.frombuffer(raw, dtype="<f4", count=n, offset=offset)
                    offset += 4 * n
                peaks = {}
                for mode, ref in refs.items():
                    case, expected = ref[i]
                    require(case["next_id"] == token == int(actual["logits"].argmax()), "greedy ID")
                    require(
                        abs(float(actual["logits"][token]) - case["scores"][-1])
                        <= 1e-5 + 1e-5 * abs(case["scores"][-1]),
                        "score",
                    )
                    peaks[mode] = G["compare"](actual, expected, i + 1)
                for mode, ref in refs.items():
                    for side in "ab":
                        for layer in (3, 7):
                            key = f"{layer}_selected_rows"
                            ranked = ref[i][1][side + "_" + key]
                            ranked = ranked[ranked >= 0]
                            if not np.array_equal(ranked, actual[key]):
                                order.append(
                                    [i + 1, mode, side, layer, ranked.tolist(), actual[key].tolist()]
                                )
                rows.append(peaks)
            require(offset == size, "trace size")
            print("PASS", gpu, action, info["generated"], flush=True)
            with (out / f"{len(reports)}.f32").open("xb") as f:
                f.write(raw[:size])
            reports.append({"receipt": receipt, "peaks": rows, "ranked_order_differences": order})
    require(sha(exe.read_bytes()) == pin, "changed executable")
    load(base)
    with (out / "report.json").open("x") as f:
        json.dump(
            {
                "lab": pin,
                "prior": PRIOR,
                "refs": PINS,
                "reports": reports,
                "t03": False,
                "release": False,
            },
            f,
            indent=2,
            allow_nan=False,
        )
    print("PASS", len(reports), sha((out / "report.json").read_bytes()))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
