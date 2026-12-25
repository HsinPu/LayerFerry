"""Bracket the in-context CUDA/NVML pair with external nvidia-smi reads."""

import csv
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SMI = Path("C:/Windows/System32/nvidia-smi.exe")
VERSION = "0.2.8-dev.48.4"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def pci_key(address):
    require(
        re.fullmatch(
            r"(?:[0-9a-fA-F]{4}|[0-9a-fA-F]{8}):[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]", address
        ),
        "PCI syntax",
    )
    return tuple(int(x, 16) for x in re.split("[:.]", address))


def validate(r, gpu, pci, total):
    require(r["id"] == gpu and pci_key(r["pci"]) == pci_key(pci), "device mismatch")
    require(type(r["window_us"]) is int and 0 <= r["window_us"] <= 100000, "sample window")
    for label in ("driver", "nvml"):
        f, t = r[label + "_free"], r[label + "_total"]
        require(type(f) is int and type(t) is int and 0 <= f <= t and t > 0, "invalid sample")
    minimum = min(r["driver_free"], r["nvml_free"])
    require(
        r["nvml_total"] == total
        and r["ceiling"] == minimum
        and r["usable"] == max(0, minimum - (256 << 20)),
        "budget",
    )


def run(*args):
    return subprocess.check_output(args, cwd=ROOT, stdin=subprocess.DEVNULL, timeout=45)


def smi():
    text = run(
        SMI,
        "--query-gpu=uuid,pci.bus_id,driver_model.current,memory.total,memory.free",
        "--format=csv,noheader,nounits",
    ).decode("ascii")
    rows = {}
    for gpu, pci, model, total, free in csv.reader(text.splitlines(), skipinitialspace=True):
        require(
            gpu not in rows and model == "WDDM" and 0 <= int(free) <= int(total),
            "unexpected SMI inventory",
        )
        rows[gpu] = {"pci": pci, "model": model, "total": int(total) << 20, "free": int(free) << 20}
    require(len({pci_key(v["pci"]) for v in rows.values()}) == len(rows) == 2, "duplicate devices")
    return rows


def main(exe, out):
    require(out.is_absolute() and not out.resolve().is_relative_to(ROOT), "external evidence")
    out.mkdir()
    pin = hashlib.sha256(exe.read_bytes()).hexdigest()
    inventory = json.loads(run(exe, "list"))
    ids = [d["id"] for d in inventory["devices"]]
    require(inventory["version"] == VERSION and len(set(ids)) == len(ids) == 2, "lab identity")
    reports = []
    for gpu in ids:
        for i in range(3):
            start = time.monotonic_ns()
            a = smi()
            row = json.loads(run(exe, "budget", gpu))
            b = smi()
            elapsed = time.monotonic_ns() - start
            require(
                set(a) == set(b) == set(ids)
                and a[gpu]["pci"] == b[gpu]["pci"]
                and a[gpu]["total"] == b[gpu]["total"],
                "changed device",
            )
            require(
                row["action"] == "budget"
                and row["device"] == gpu
                and row["version"] == VERSION
                and row["driver"] == inventory["driver"]
                and row["context_released"] is True,
                "receipt",
            )
            r = row["result"]
            require(r["reserve"] == 256 << 20 and r["probe_bytes"] == 16 << 20, "probe sizes")
            for phase in ("before", "held", "after"):
                validate(r[phase], gpu, a[gpu]["pci"], a[gpu]["total"])
            reports.append(
                {
                    "trial": i,
                    "elapsed_ns": elapsed,
                    "smi_before": a[gpu],
                    "receipt": row,
                    "smi_after": b[gpu],
                }
            )
            print(gpu, i, r["before"]["driver_free"], r["before"]["nvml_free"], r["before"]["usable"])
    require(hashlib.sha256(exe.read_bytes()).hexdigest() == pin, "changed binary")
    with (out / "report.json").open("x") as f:
        json.dump(
            {"lab": pin, "inventory": inventory, "reports": reports, "t03": False, "release": False},
            f,
            indent=2,
        )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))