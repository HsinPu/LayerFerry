"""Workstation-only preflight. A passing workspace is NOT a graph release."""

import hashlib
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(os.environ["LOCALAPPDATA"]) / "LayerFerry"
OLD = BASE / "v028-954129c9"
ADMISSION = BASE / "v0134-gate-01/confirmed/admission.json"
PIN = "bbc73bea486d184c93a41fa46527b221e04df016e6d47ddc2f11c3c1770ec07a"
PINS = {
    "native.json": "0d0eb44e40be5661adbecafa24c771a8232b68ac14c6298fed8c892fdc97bea3",
    "stable.json": "d2b2882d8a0d0037a54123b90997e75931cf35fce19ed476f8a82475604c83b8",
    "ops/report.json": "cebe65f43df87365af2b3fde00e8e7642b5757515d5ba062adb5aad549bfe877",
    "gdn/report.json": "a7743ad4528ca243b269a47989a9c5f1d84c696c8e50a5c27d26ef12f493c0a7",
    "qsa/report.json": "4dab150a4296bcf120c93868c379355ed813d9855ee53bb9d843050171e08fe9",
    "moe/report.json": "153327061c359656e956554ee5c72719ffd33bff1f0057c58c8486146b55e51a",
    "final/report.json": "42ccd63d9ccc19aaad092f2e3aaa521ca5359685beabe20d916ad40d9a3ab626",
}
VERSION = "0.2.8-dev.48.4"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def pinned(path, digest):
    raw = path.read_bytes()
    require(sha(raw) == digest, f"changed {path.name}")
    return json.loads(raw)


def verify(actual, expected):
    def encode(x):
        return json.dumps(x, sort_keys=True, allow_nan=False)

    require(encode(actual) == encode(expected), "evidence mismatch")


def policy():
    return {
        "scope": "workspace-only",
        "graph": False,
        "t03": False,
        "release": False,
        "compatibility": "FAIL",
        "next": "independent graph scope review",
    }


def expected():
    def layout(spec):
        slots = []
        cursor = 256
        for name, size in spec:
            slots.append({"name": name, "bytes": size, "start": cursor})
            cursor += ((size + 255) // 256 + 1) * 256
        return {"slots": slots, "bytes": cursor}

    def digest(layout, tag):
        h = hashlib.sha256()
        for i, slot in enumerate(layout["slots"]):
            h.update(bytes([tag + i]) * slot["bytes"])
        return h.hexdigest()

    state = layout(
        [
            ("qsa" + str(i), 4224 * 128 * 3 * 4 + 1056 * 128 * 4)
            if i in (3, 7)
            else ("gdn" + str(i), (8192 + 1536) * 4)
            for i in range(8)
        ]
        + [("ple", 1160)]
    )
    work = layout(
        [
            ("residual_a", 128),
            ("residual_b", 128),
            ("hidden", 32),
            ("gdn_frame", 53504),
            ("qsa_frame", 162156),
            ("moe_frame", 14576),
            ("logits_and_id", 993284),
        ]
    )
    return {
        "plan": {"state": state, "work": work, "total": state["bytes"] * 2 + work["bytes"]},
        "reserved_bytes": 268435456,
        "before": digest(state, 1),
        "after": digest(state, 64),
        "scratch": digest(work, 112),
        "position": 1,
        "partial_rejected": True,
        "stale_rejected": True,
        "guard_rejected": True,
        "released": True,
    }


def verify_handoff(data, inventory, gpu_hash, fixture, expected_result):
    rows = [
        {
            "action": "handoff",
            "version": VERSION,
            "driver": inventory["driver"],
            "device": d["id"],
            "context_released": True,
            "result": expected_result,
        }
        for d in inventory["devices"]
    ]
    verify(data, {"fixture": fixture, "exe": gpu_hash, "invalid": 3, "reports": rows})


def main(lab, cpu, job):
    require(
        job.is_absolute() and not job.resolve().is_relative_to(ROOT) and job.resolve() != OLD.resolve(),
        "external run only",
    )
    out = job / "workspace.json"
    require(not out.exists(), "new run required")

    def run(*args):
        return subprocess.check_output(args, timeout=60, cwd=ROOT)

    gpu_hash = sha(lab.read_bytes())
    cpu_hash = sha(cpu.read_bytes())
    require(run(cpu, "--version").decode().strip() == "layerferry " + VERSION, "CPU version")
    inventory = json.loads(run(lab, "list"))
    require(inventory["version"] == VERSION, "lab version")

    def audit():
        admission = pinned(ADMISSION, PIN)["gate"]
        verify(
            admission,
            {
                "scope": "isolated-device-primitives-only",
                "experiment": True,
                "compatibility": "FAIL",
                "primary": "stable-index-v1",
                "t03": False,
                "release": False,
            },
        )
        sums = {}
        for name, h in PINS.items():
            old = pinned(OLD / name, h)
            gpu = "/" in name
            old["exe"] = gpu_hash if gpu else cpu_hash
            if gpu:
                old["inventory"]["version"] = VERSION
                verify(inventory, old["inventory"])
                for row in old["reports"]:
                    row.get("receipt", row)["version"] = VERSION
            raw = (job / name).read_bytes()
            sums[name] = sha(raw)
            try:
                verify(json.loads(raw), old)
            except ValueError as e:
                raise ValueError(name + " changed relative to pinned baseline") from e
        helper = Path(__file__).with_name("check_cuda_handoff.py")
        h = runpy.run_path(str(helper))
        inputs = h["packet"](BASE / "close-v0133-01/refs/stable/a/stable/one-0.npz")
        states = [h["state"](inputs, i) for i in range(9)]
        expected_result = {
            "graph": False,
            "scope": "transport-only",
            "before": states[0],
            "after": states[-1],
            "partial": states[1:],
            "rows": [sha(x) for x in inputs],
            "position": 1,
            "corrupt_rejected": True,
            "stale_rejected": True,
        }
        raw = (job / "handoff/report.json").read_bytes()
        verify_handoff(json.loads(raw), inventory, gpu_hash, h["PIN"], expected_result)
        sums["handoff/report.json"] = sha(raw)
        return sums

    sums = audit()
    wanted = expected()
    rows = []
    for dev in inventory["devices"]:
        for _ in range(2):
            row = json.loads(run(lab, "workspace", dev["id"]))
            verify(
                row,
                {
                    "action": "workspace",
                    "context_released": True,
                    "device": dev["id"],
                    "driver": inventory["driver"],
                    "version": VERSION,
                    "result": wanted,
                },
            )
            rows.append(row)
    verify(audit(), sums)
    require(sha(lab.read_bytes()) == gpu_hash and sha(cpu.read_bytes()) == cpu_hash, "build changed")
    result = {
        "version": VERSION,
        "workspace": "PASS",
        "policy": policy(),
        "prior": PIN,
        "reports": sums,
        "lab": gpu_hash,
        "cpu": cpu_hash,
        "rows": rows,
        "checker": sha(Path(__file__).read_bytes()),
    }
    with out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    verify(json.loads(out.read_bytes()), result)
    print("PASS", len(rows), wanted["plan"]["total"], sha(out.read_bytes()), policy())


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))