import json
import runpy
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent


def verify(raw, p):
    data = json.loads(raw)
    model = HERE.parents[1] / "models/Tiny-Qwen4"
    layers = runpy.run_path(str(HERE / "check_moe.py"))["load"](model)

    def require(ok, label):
        if not ok:
            raise ValueError("mapped " + label)

    require(data["model"] == p["expected_model_id"] and data["retry"] == [14510], "retry")
    x = (((37 * np.arange(8) + 11) % 127) - 63).astype("f4") / 64
    faults = []
    for i, row in zip(range(16), data["cases"], strict=True):
        layer = i // 2
        expert = 31 * (i % 2)
        w = layers[layer]
        require([layer, expert] == [row["layer"], row["expert"]], "order")
        pair = w["experts.gate_up_proj"][expert]
        g, u = np.split(pair, 2)
        down = w["experts.down_proj"][expert]
        for event, (kind, a, b) in zip(
            row["records"],
            [
                ("clean", g, u),
                ("transpose", g.T.reshape(128, 8), u),
                ("stride", pair.flatten()[::2].reshape(128, 8), u),
                ("swap", u, g),
                ("restored", g, u),
            ],
            strict=True,
        ):
            gate = a @ x
            result = down @ ((gate / (1 + np.exp(-gate))) * (b @ x))
            require(event["kind"] == kind, "mode")
            for key, expected in [("gate", gate), ("output", result)]:
                actual = np.asarray(event[key])
                require(
                    actual.shape == expected.shape
                    and np.isfinite(actual).all()
                    and np.all(abs(actual - expected) <= 1e-5 + 1e-5 * abs(expected)),
                    key,
                )
            if kind == "clean":
                baseline = event
            elif kind == "restored":
                require(
                    event["gate"] == baseline["gate"] and event["output"] == baseline["output"],
                    "restore",
                )
            else:
                delta = np.flatnonzero(
                    abs(np.array(event["gate"]) - baseline["gate"])
                    > 1e-5 + 1e-5 * np.abs(baseline["gate"])
                )
                require(len(delta) > 0 and event["output"] != baseline["output"], "inactive fault")
                faults.append([layer, expert, kind, int(delta[0])])
    _, table, _ = runpy.run_path(str(HERE / "check_ple_hc.py"))["load"]()
    r = data["ple"]
    ids = [190, 862, 1286, 1954, 2348, 3164, 3609, 4103, 4777, 5511, 6116, 6608, 6868, 7490, 8320, 9125]
    wrong = table.reshape(128, 72)[sorted(range(128), key=str)].ravel()[ids].tolist()
    require(
        r["rows"] == ids
        and r["restored"] == r["clean"] == table[ids].tolist()
        and r["lexical"] == wrong != r["clean"],
        "lexical",
    )
    return {
        "status": "PASS",
        "first_gate": faults,
        "lexical_first": int(np.flatnonzero(np.array(wrong) != r["clean"])[0]),
    }