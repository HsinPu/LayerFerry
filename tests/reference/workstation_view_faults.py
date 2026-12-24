"""Inject faults into isolated copies of actual Rust Y06 loader observations."""

import copy
import runpy
from pathlib import Path


def exercise(data, plan):
    m = runpy.run_path(str(Path(__file__).with_name("workstation_views.py")))
    summary = m["check"](data, plan)
    want = m["expected"](data["inventory"])
    clean = data["views"]
    results = []

    def reject(kind, rows, first):
        try:
            m["compare"](rows, want)
        except ValueError as e:
            if str(e) != "Y06 " + first:
                raise ValueError("unexpected first divergence " + str(e)) from e
            results.append({"case": kind, "first": first})
        else:
            raise ValueError("accepted " + kind)

    def mutate(i):
        rows = clean.copy()
        rows[i] = copy.deepcopy(clean[i])
        return rows

    for i, row in enumerate(clean):
        if row["transform"] != "split_gate_up":
            continue
        key = row["key"]
        rows = mutate(i)
        rows[i]["shape"][-2:] = reversed(rows[i]["shape"][-2:])
        reject("transpose", rows, key)
        rows = mutate(i)
        rows[i]["source_stride"][-1] = 4
        reject("bf16-stride", rows, key)
        rows = mutate(i)
        rows[i]["destination_stride"][-1] = 2
        reject("fp32-stride", rows, key)
        rows = mutate(i)
        rows[i]["source"][0] += 2
        reject("span", rows, key)
        for expert in (0, 31):
            rows = mutate(i)
            a, b = rows[i]["parts"][2 * expert : 2 * expert + 2]
            a[2], b[2] = b[2], a[2]
            reject("swap-" + str(expert), rows, key)
    ple = [i for i, row in enumerate(clean) if row["allocation"] == "ple_table"]
    rows = clean.copy()
    for i, row in zip(ple, sorted((clean[k] for k in ple), key=lambda x: x["key"]), strict=True):
        rows[i] = row
    reject("lexical", rows, "order or omission")
    reject("missing", clean[:-1], "order or omission")
    reject("duplicate", clean + [clean[0]], clean[0]["key"])
    i = ple[-1]
    rows = mutate(i)
    rows[i]["offset"] -= 144
    reject("overlap", rows, clean[i]["key"])
    rows = mutate(i)
    rows[i]["digest"] = "0" * 64
    reject("bf16-bits", rows, clean[i]["key"])
    if len(results) != 53 or m["check"](data, plan) != summary:
        raise ValueError("mapping recovery")
    return {
        "status": "PASS",
        "stage": "view-comparator",
        "rejected": len(results),
        "faults": results,
        "restored": summary,
    }
