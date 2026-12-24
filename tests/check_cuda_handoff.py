"""Isolated byte transport only. This does not execute a transformer graph."""

import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

PIN = "72c6dc040ce0eac66e89877aca2b133da627c0e4643045582933dc8c85222938"
VERSION = "0.2.8-dev.12"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def packet(path):
    raw = path.read_bytes()
    require(sha(raw) == PIN, "reference changed")
    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        rows = [f[f"a_{i}_residual"].astype("<f4") for i in range(8)]
    require(all(r.shape == (32,) and np.isfinite(r).all() for r in rows), "layout")
    return [r.tobytes() for r in rows]


def state(rows, count):
    h = hashlib.sha256()
    for i in range(8):
        size = 7028736 if i in (3, 7) else 38912
        head = rows[i] if i < count else bytes(128)
        h.update(head)
        h.update(bytes(size - len(head)))
    h.update(bytes(1160))
    return h.hexdigest()


def main(exe, fixture, out):
    require(
        out.is_absolute() and not out.resolve().is_relative_to(Path(__file__).resolve().parents[1]),
        "external evidence only",
    )
    out.mkdir()
    pin = sha(exe.read_bytes())
    rows = packet(fixture)
    data = b"".join(rows)
    before = state(rows, 0)
    after = state(rows, 8)
    inventory = json.loads(subprocess.check_output([exe, "list"], timeout=30))
    ids = [d["id"] for d in inventory["devices"] if d["cc"] == [7, 5]]
    require(len(set(ids)) == len(ids) == 2, "two distinct devices required")
    reports = []
    for gpu in ids:
        p = subprocess.run([exe, "handoff", gpu], input=data, capture_output=True, timeout=90)
        require(p.returncode == 0, p.stderr.decode(errors="replace"))
        r = json.loads(p.stdout)
        v = r["result"]
        require(
            r["action"] == "handoff"
            and r["device"] == gpu
            and r["version"] == VERSION
            and r["context_released"] is True,
            "identity",
        )
        require(v["scope"] == "transport-only" and v["graph"] is False and v["position"] == 1, "scope")
        require(
            v["before"] == before
            and v["after"] == after
            and v["partial"] == [state(rows, n) for n in range(1, 9)],
            "state drift",
        )
        require(
            v["rows"] == [sha(x) for x in rows]
            and v["stale_rejected"] is True
            and v["corrupt_rejected"] is True,
            "fault checks",
        )
        reports.append(r)
    for bad in (data[:-1], data + b"x", data[128:] + data[:128]):
        r = subprocess.run([exe, "handoff", ids[0]], input=bad, capture_output=True, timeout=30)
        require(
            r.returncode == 4 and not r.stdout and b"handoff input" in r.stderr, "bad packet accepted"
        )
    require(
        sha(exe.read_bytes()) == pin and reports[0]["result"] == reports[1]["result"], "nonrepeatable"
    )
    with (out / "report.json").open("x") as f:
        json.dump({"exe": pin, "fixture": PIN, "reports": reports, "invalid": 3}, f, indent=2)
    print("PASS", len(reports), sha((out / "report.json").read_bytes()))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
