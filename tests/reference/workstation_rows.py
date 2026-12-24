"""Recompute every LM projection from observed inputs, not an upstream graph oracle."""

import csv
import hashlib
import json
import runpy
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def check(ok, where):
    if not ok:
        raise ValueError("all-rows: " + str(where))


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def verify(raw, plan, greedy):
    inventory = (ROOT / "docs/tiny-qwen4-tensors.csv").read_bytes().replace(b"\r\n", b"\n")
    check(digest(inventory) == plan["spec"]["inventory"], "inventory")
    meta = {r["source_key"]: r for r in csv.DictReader(inventory.decode().splitlines())}
    data = (ROOT / "models/Tiny-Qwen4/model.safetensors").read_bytes()

    def load(name):
        r = meta[name + ".weight"]
        blob = data[int(r["start_byte"]) : int(r["end_byte"])]
        check(digest(blob) == r["sha256"], name)
        return (
            (np.frombuffer(blob, "<u2").astype("<u4") << 16)
            .view("<f4")
            .reshape(tuple(map(int, r["shape"].split("x"))))
        )

    mix = [
        load("model.language_model.hyper_connection_mixer." + k)
        for k in ("hc_norm", "input_mix_weight_down", "input_mix_weight_up")
    ] + [None]
    formula = runpy.run_path(str(HERE / "hc_ref.py"))["formula"]
    weight = load("lm_head").T.copy()
    check(weight.shape == (8, 248320), "head shape")
    x = np.empty(248320, dtype="<f4")
    scratch = np.empty_like(x)
    records = iter(raw.splitlines())
    cases = {}
    ple = []
    prefix = {}
    series = [(17 * i + 42) % 8192 for i in range(4224)]
    for name, n, c, f in [
        ("one", 1, 1, 0),
        ("ple", 3, 3, 0),
        ("ple-cut", 3, 2, 0),
        ("replay", 32, 8, 8),
        ("greedy", 32, 8, 0),
        ("long", 4096, 512, 128),
    ]:
        inputs = [7, 0, 42] if n == 3 else series[:n]
        forced = series[n : n + f]
        generated = greedy if name == "greedy" else []
        feedback = forced or generated
        inputs = inputs + feedback[:-1]
        forwards = (n + c - 1) // c
        for i, token in enumerate(inputs):
            line = next(records, None)
            check(line, (name, i))
            row = json.loads(line)
            ticket = i // c if i < n else forwards + i - n
            check(
                (row["case"], row["position"], row["ticket"], row["id"]) == (name, i, ticket, token),
                (name, i, "position"),
            )
            h = np.asarray(row["hidden"], dtype="<f4")
            res = np.asarray(row["residual"], dtype="<f4")
            check(
                h.shape == (8,)
                and res.shape == (32,)
                and np.isfinite(h).all()
                and np.isfinite(res).all(),
                (name, i, "shape"),
            )
            expected = formula(res, None, mix)["mixed"]
            check((abs(h - expected) <= 1e-5 + 1e-5 * abs(expected)).all(), (name, i, "mixer"))
            np.multiply(weight[0], h[0], out=x)
            for j in range(1, 8):
                np.multiply(weight[j], h[j], out=scratch)
                np.add(x, scratch, out=x)
            best = int(x.argmax())
            check(
                np.isfinite(x).all()
                and row["sha"] == digest(x)
                and row["best"] == best
                and row["score"] == float(x[best]),
                (name, i, "projection"),
            )
            if name == "one":
                check(best == 14510, "seed")
            if name == "greedy" and i >= 31:
                check(best == generated[i - 31], "greedy")
            if n == 3:
                record = (row["ple"], row["sha"])
                if name == "ple":
                    ple.append(record)
                else:
                    check(ple[i] == record, "PLE split")
                if i == 2:
                    check(
                        row["ple"]
                        == [
                            190,
                            862,
                            1286,
                            1954,
                            2348,
                            3164,
                            3609,
                            4103,
                            4777,
                            5511,
                            6116,
                            6608,
                            6868,
                            7490,
                            8320,
                            9125,
                        ],
                        "PLE lookup",
                    )
            elif i < 39 and (name != "greedy" or i < 32):
                check(prefix.setdefault(i, row["sha"]) == row["sha"], "shared prefix")
        end = json.loads(next(records, b"{}"))
        reason = "replay_complete" if f else ("length" if generated else "observe")
        tickets = forwards + len(feedback[:-1])
        check(
            end
            == {
                "end": name,
                "processed": len(inputs),
                "forwards": tickets,
                "model": plan["expected_model_id"],
                "forced": f,
                "tail": forced[-1] if f else None,
                "generated": generated,
                "stop": reason,
                "last": row["sha"],
            },
            (name, "terminal"),
        )
        cases[name] = {
            "processed": len(inputs),
            "forwards": tickets,
            "tail": end["tail"],
            "argmax": best,
        }
    check(next(records, None) is None, "trailing data")
    return {
        "status": "PASS",
        "cases": cases,
        "width": len(x),
        "rows": sum(r["processed"] for r in cases.values()),
    }
