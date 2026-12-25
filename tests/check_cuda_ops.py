"""Run fixed GPU probes on both workstation devices, preserving fresh evidence."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(exe, out):
    require(
        out.is_absolute() and not out.resolve().is_relative_to(Path(__file__).resolve().parents[1]),
        "external output required",
    )
    out.mkdir()
    pin = digest(exe)

    def run(*args):
        p = subprocess.run([exe, *args], capture_output=True, timeout=90)
        require(p.returncode == 0, f"{args}: {p.stderr!r}")
        return json.loads(p.stdout)

    inventory = run("list")
    ids = [d["id"] for d in inventory["devices"] if d["cc"] == [7, 5]]
    require(len(set(ids)) == len(ids) == 2, "two distinct sm_75 cards required")
    reports = []
    for gpu in ids:
        for _ in range(2):
            row = run("ops", gpu)
            require(
                row["device"] == gpu
                and row["context_released"] is True
                and row["action"] == "ops"
                and row["version"] == "0.2.8-dev.48.4",
                "identity",
            )
            cases = row["result"]["cases"]
            require(
                [(c["op"], c["width"]) for c in cases]
                == [
                    ("rms", 8),
                    ("rms", 32),
                    ("rms", 64),
                    ("rms", 128),
                    ("silu", 257),
                    ("rope", 64),
                    ("rope", 128),
                ],
                "operator coverage",
            )
            require(
                all(c["count"] == c["width"] * 7 and 0 <= c["max_ratio"] <= 1 for c in cases),
                "numerical failure",
            )
            require(row["result"]["overflow_rejected"] is True, "overflow accepted")
            if reports:
                require(row["result"] == reports[0]["result"], "nonrepeatable GPU result")
            reports.append(row)
    require(digest(exe) == pin, "binary changed")
    with (out / "report.json").open("x") as f:
        json.dump({"exe": pin, "inventory": inventory, "reports": reports}, f, indent=2)
    print("PASS", len(reports), cases, digest(out / "report.json"))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))