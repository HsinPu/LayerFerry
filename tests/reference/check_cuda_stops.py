"""Controlled EOS tests: exactly one score differs from an independently verified run."""

import io
import json
import runpy
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

M = runpy.run_path(str(Path(__file__).with_name("check_cuda_matrix.py")))
G = M["G"]
require, sha = M["require"], M["sha"]


def contract(base, r, n, target):
    require(
        r["injection"] == [n, target]
        and r["reason"] == "stop"
        and r["steps"] == r["position"] == 31 + n,
        "stop position",
    )
    require(
        r["generated"] == base["generated"][: n - 1] + [target]
        and r["id"] == target
        and r["scores"] == base["scores"][: n - 1] + [1e6],
        "prediction",
    )
    require(
        r["consumed"] == base["consumed"][: 31 + n]
        and r["last_input"] == r["consumed"][-1]
        and r["feedback_count"] == n - 1,
        "feedback after stop",
    )
    require(
        r["sampled"] == list(range(32, 32 + n))
        and r["states"] == base["states"][:n]
        and r["state"] == r["states"][-1],
        "post-stop state",
    )


def verify_control(base, r, items):
    require(
        r["injection"] is None and r["feedback_count"] == 7 and r["last_input"] == r["consumed"][-1],
        "control",
    )
    for mode, pin in M["D"]["PINS"].items():
        folder = base / "close-v0133-01/refs" / mode / "a" / mode
        manifest = (folder / "reference.json").read_bytes()
        require(sha(manifest) == pin, "manifest")
        cases = [c for c in json.loads(manifest)["cases"] if c["name"] == "greedy"]
        require(len(cases) == 8, "control coverage")
        for i, c in enumerate(cases):
            raw = (folder / c["file"]).read_bytes()
            require(sha(raw) == c["sha256"], "oracle")
            with np.load(io.BytesIO(raw), allow_pickle=False) as ref:
                check = M["compare"](c, ref, "graph-prompt", r, items[32 + i])
                require(not check["failures"], "unqualified control")


def main(exe, base, out):
    require(out.is_absolute() and not out.resolve().is_relative_to(G["ROOT"]), "external output")
    out.mkdir()
    pin = sha(exe.read_bytes())

    def run(*args):
        return subprocess.check_output(
            [exe, *args], cwd=G["ROOT"], stdin=subprocess.DEVNULL, timeout=120
        )

    ids = [d["id"] for d in json.loads(run("list"))["devices"] if d["cc"] == [7, 5]]
    require(len(set(ids)) == len(ids) == 2, "devices")
    reports = []
    seen = {}
    for index, gpu in enumerate(ids):
        for action in ["graph-prompt", *[f"graph-stop{x}-{n}" for x in (44, 46) for n in (1, 4, 8)]]:
            raw = run(action, gpu)
            path = out / f"{index}-{action}.bin"
            with path.open("xb") as f:
                f.write(raw)
            require(sha(path.read_bytes()) == sha(raw), "write mismatch")
            n = 8 if action == "graph-prompt" else int(action[-1])
            size = sum(4 * sum(M["layout"](i).values()) for i in range(32, 32 + n))
            receipt = json.loads(raw[size:])
            r = receipt["result"]
            require(
                receipt["version"] == G["VERSION"]
                and receipt["device"] == gpu
                and receipt["action"] == action
                and receipt["context_released"] is True
                and r["trace"] == sha(raw[:size]),
                "identity",
            )
            if action == "graph-prompt":
                control, items = M["parse"](
                    raw, action, {"device": gpu, "action": action, "sha": sha(raw)}
                )
                verify_control(base, control, items)
                prefix = raw[:size]
            else:
                target = 248044 if action.startswith("graph-stop44-") else 248046
                contract(control, r, n, target)
                for k in [
                    "chunk",
                    "prefill_commits",
                    "prompt_len",
                    "input",
                    "cubin",
                    "fallback",
                    "feedback",
                    "layers",
                    "rollback",
                    "retry_at",
                    "arena_bytes",
                ]:
                    require(r[k] == control[k], k)
                expected = bytearray(prefix[:size])
                struct.pack_into("<f", expected, size - 4 * (248320 - target), 1e6)
                require(raw[:size] == expected and raw[:size] != prefix[:size], "not one score change")
                logits = np.frombuffer(raw, dtype="<f4", count=248320, offset=size - 4 * 248320)
                require(int(logits.argmax()) == target, "greedy")
            pair = (r["trace"], r["states"], r["generated"], r["scores"], r["cubin"])
            require(seen.setdefault(action, pair) == pair, "cross-device")
            reports.append({"file": path.name, "sha": sha(raw), "receipt": receipt})
            print("PASS", index, action, r["reason"], r["position"], r["feedback_count"], flush=True)
    require(sha(exe.read_bytes()) == pin and len(reports) == 14, "incomplete")
    with (out / "report.json").open("x") as f:
        json.dump(
            {
                "lab": pin,
                "references": M["D"]["PINS"],
                "reports": reports,
                "scope": "controlled-score-only",
                "t03": False,
                "release": False,
            },
            f,
            allow_nan=False,
            indent=2,
        )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
