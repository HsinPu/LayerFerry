"""One binary, isolated lab dispatch and schema-1 verification. Not a T03 suite."""

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = runpy.run_path(str(HERE / "reference/check_cuda_decode.py"))
G = D["G"]
B = runpy.run_path(str(HERE / "check_cuda_budget.py"))
audit = runpy.run_path(str(HERE / "audit_verify.py"))["audit"]
require, sha = D["require"], D["sha"]


def main(exe, base, pair, suite, out):
    require(out.is_absolute() and not out.resolve().is_relative_to(G["ROOT"]), "external output")
    out.mkdir()
    pin = sha(exe.read_bytes())
    proof = audit(pair, suite, exe)
    require(proof["exe"] == pin and len(proof["runs"]) == 2, "verification")
    refs = D["load"](base)
    version = G["VERSION"]
    lab = ["lab", "cuda"]

    def call(*args, hide=False, code=0):
        env = os.environ.copy()
        if hide:
            env["CUDA_VISIBLE_DEVICES"] = "-1"
        p = subprocess.run(
            [exe, *args],
            cwd=G["ROOT"],
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=150,
        )
        require(
            p.returncode == code and sha(exe.read_bytes()) == pin,
            f"{args} {p.returncode} {p.stderr[:300]}",
        )
        if code:
            require(not p.stdout and json.loads(p.stderr)["outer_exit"] == code, "error contract")
        return p.stdout if not code else p.stderr

    require(call("--version", hide=True).decode().strip() == "layerferry " + version, "version")
    cpu = json.loads(
        call(
            "tiny",
            "infer",
            "--model-dir",
            G["ROOT"] / "models/Tiny-Qwen4",
            "--ids",
            "42",
            "--max-new-tokens",
            "8",
            hide=True,
        )
    )
    require(
        cpu["backend"] == "rust-cpu-fp32"
        and cpu["model_id"] == proof["model_id"]
        and cpu["generated_ids"] == refs["stable"][-1][0]["generated"],
        "cpu route",
    )
    neg = json.loads(call(*lab, "list", hide=True, code=4))
    require(neg["fallback"] is False and "NO_DEVICE" in neg["reason"], "hidden CUDA negative control")
    inventory = json.loads(call(*lab, "list"))
    ids = [x["id"] for x in inventory["devices"] if x["cc"] == [7, 5]]
    require(inventory["version"] == version and len(set(ids)) == len(ids) == 2, "expected pair")
    for args in [
        ("graph-stop44-1", ids[0]),
        ("graph-eight-retry", ids[0]),
        ("graph-eight", "0"),
        ("list", "extra"),
    ]:
        call(*lab, *args, hide=True, code=2)
    smi = B["smi"]()
    reports = []
    first = None
    for gpu in ids:
        budget = json.loads(call(*lab, "budget", gpu))
        raw = call(*lab, "graph-eight", gpu)
        offset = 0
        peaks = {k: [] for k in refs}
        for i in range(8):
            actual = {}
            for key, n in G["layout"](i + 1).items():
                actual[key] = np.frombuffer(raw, "<f4", n, offset)
                offset += 4 * n
            for mode, steps in refs.items():
                case, expected = steps[i]
                require(int(actual["logits"].argmax()) == case["next_id"], "prediction")
                peaks[mode].append(G["compare"](actual, expected, i + 1))
        row = json.loads(raw[offset:])
        info = row["result"]
        for receipt, action in [(budget, "budget"), (row, "graph-eight")]:
            require(
                receipt["device"] == gpu
                and receipt["driver"] == inventory["driver"]
                and receipt["version"] == version
                and receipt["action"] == action
                and receipt["context_released"] is True,
                "device identity",
            )
        for phase in ("before", "held", "after"):
            B["validate"](budget["result"][phase], gpu, smi[gpu]["pci"], smi[gpu]["total"])
        D["check_steps"](info, "graph-eight")
        require(
            info["generated"] == cpu["generated_ids"]
            and info["injection"] is None
            and info["trace"] == sha(raw[:offset]),
            "cross backend",
        )
        require(
            len(info["scores"]) == 8
            and np.allclose(info["scores"], refs["stable"][-1][0]["scores"], atol=1e-5, rtol=1e-5),
            "prediction scores",
        )
        identity = (info["trace"], info["states"], info["cubin"])
        first = first or identity
        require(first == identity, "device drift")
        file = out / f"{gpu}.bin"
        with file.open("xb") as f:
            f.write(raw)
        require(sha(file.read_bytes()) == sha(raw), "capture changed")
        reports.append({"budget": budget, "receipt": row, "sha": sha(raw), "peaks": peaks})
        print("PASS", gpu, info["generated"], flush=True)
    require(audit(pair, suite, exe) == proof and sha(exe.read_bytes()) == pin, "verification changed")
    with (out / "report.json").open("x") as f:
        json.dump(
            {
                "scope": "same-exe-smoke",
                "exe": pin,
                "verify": proof,
                "cpu": cpu,
                "no_device": neg,
                "reports": reports,
                "refs": D["PINS"],
                "t03": False,
                "release": False,
            },
            f,
            indent=2,
            allow_nan=False,
        )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
