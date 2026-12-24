"""Exercise Z06 publication using bytes from this suite's CPU dispatch capture."""

import errno
import hashlib
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
W = runpy.run_path(str(HERE / "retention.py"))
Writer = W["Writer"]


def require(value, label):
    if not value:
        raise ValueError("Z06 IO " + label)


def source(job):
    raw = (job / "z05.log").read_bytes()
    require(0 < len(raw) <= W["budget"]("long")["archive_bytes"], "payload")
    return raw


def child(job, mode):
    data = source(job)
    folder = job / "retention-io" / mode
    writer = Writer(folder, "long")
    writer.event({"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)})

    def partial(f, buf):
        n = f.write(buf[: len(buf) // 2])
        f.flush()
        os.fsync(f.fileno())
        if mode == "interrupt":
            os._exit(73)
        if mode == "enospc":
            raise OSError(errno.ENOSPC, "injected capacity loss")
        return n

    if mode in ("short", "interrupt", "enospc"):
        writer.write = partial
    if mode == "quota":
        writer.quota = writer.used + writer.plan["terminal_bytes"] + len(data) - 1
    try:
        writer.publish("dispatch.bin", data, writer.plan["archive_bytes"])
    except ValueError as exc:
        require(
            str(exc).startswith("EVIDENCE/INCOMPLETE:") and mode in ("quota", "short", "enospc"),
            "wrong failure",
        )
        require(writer.closed == (mode != "quota") and writer.events == 1, "writer state")
        return 4
    require(mode == "retry", "failed open")
    return 0


MODES = {"interrupt": 73, "short": 4, "enospc": 4, "quota": 4, "retry": 0}


def verify(job):
    data = source(job)
    root = job / "retention-io"
    receipts = json.loads((root / "exits.json").read_bytes())
    require(receipts == MODES, "exits")
    require({x.name for x in root.iterdir()} == set(MODES) | {"exits.json"}, "runs")
    event = W["encode"]({"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)})
    for mode in MODES:
        folder = root / mode
        require((folder / "event-000.json").read_bytes() == event, "event")
        rest = [x for x in folder.iterdir() if x.name != "event-000.json"]
        if mode == "interrupt":
            require(
                len(rest) == 1
                and rest[0].name.startswith("tmp")
                and rest[0].read_bytes() == data[: len(data) // 2],
                "unpublished prefix",
            )
        elif mode == "retry":
            require(
                len(rest) == 1 and rest[0].name == "dispatch.bin" and rest[0].read_bytes() == data,
                "recovery",
            )
        else:
            require(not rest, "partial publication")
    return {
        "status": "PASS",
        "exits": receipts,
        "bytes": len(data),
        "interrupted_bytes": len(data) // 2,
    }


def run(job, env):
    root = job / "retention-io"
    root.mkdir()
    statuses = {}
    for mode, expected in MODES.items():
        r = subprocess.run(
            [sys.executable, "-I", "-X", "utf8", __file__, job, mode], env=env, timeout=90, check=False
        )
        require(r.returncode == expected, mode)
        statuses[mode] = r.returncode
        try:
            Writer(root / mode, "long")
        except FileExistsError:
            pass
        else:
            raise ValueError("reused directory")
    with (root / "exits.json").open("xb") as f:
        f.write(W["encode"](statuses))
    return verify(job)


if __name__ == "__main__":
    require(len(sys.argv) == 3 and sys.argv[2] in MODES, "arguments")
    sys.exit(child(Path(sys.argv[1]), sys.argv[2]))
