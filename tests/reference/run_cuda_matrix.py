"""Capture bounded graph runs serially, one GPU at a time. Not a PASS checker."""

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ACTIONS = (
    "graph-long",
    "graph-long-retry",
    "graph-chunk127",
    "graph-chunk512",
    "graph-eight",
    "graph-ple",
    "graph-separator",
    "graph-other-stop",
    "graph-bounds",
    "graph-prompt",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def capture(exe, out):
    if not out.is_absolute() or out.resolve().is_relative_to(ROOT):
        raise ValueError("external output only")
    out.mkdir()
    pin = digest(exe)
    inventory = json.loads(subprocess.check_output([exe, "list"], cwd=ROOT, timeout=30))
    ids = [d["id"] for d in inventory["devices"] if d["cc"] == [7, 5]]
    if len(set(ids)) != 2 or len(ids) != 2:
        raise ValueError("two cards required")
    jobs = []
    for i, gpu in enumerate(ids):
        for action in ACTIONS:
            name = action
            path = out / f"{i}-{action}.bin"
            start = time.monotonic()
            with path.open("xb") as stream:
                p = subprocess.run(
                    [exe, name, gpu], stdin=subprocess.DEVNULL, stdout=stream, cwd=ROOT, timeout=1200
                )
            if p.returncode != 0 or digest(exe) != pin:
                raise ValueError(f"failed {name} {gpu}")
            jobs.append(
                {
                    "device": gpu,
                    "action": name,
                    "file": path.name,
                    "sha": digest(path),
                    "seconds": time.monotonic() - start,
                }
            )
            print("captured", i, name, path.stat().st_size, flush=True)
    with (out / "capture.json").open("x") as f:
        json.dump({"exe": pin, "inventory": inventory, "jobs": jobs}, f, indent=2)


if __name__ == "__main__":
    capture(*map(Path, sys.argv[1:]))
