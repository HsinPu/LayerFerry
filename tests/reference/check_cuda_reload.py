"""Bounded reload/long-short stress in one private CUDA context per UUID."""

import json
import runpy
import sys
from pathlib import Path

R = runpy.run_path(str(Path(__file__).with_name("check_cuda_resident.py")))
M = R["M"]
require, sha = R["require"], R["sha"]


def ledger(before, after, size):
    for values in (before, after):
        require(
            len(values) == 4
            and all(type(x) is int and x >= 0 for x in values)
            and values[:2] == values[2:],
            "unreleased arena",
        )
    require(
        [a - b for b, a in zip(before, after, strict=True)] == [4, size, 4, size], "allocation mismatch"
    )


def plan(index):
    require(type(index) is int and 0 <= index < 3, "wrong round")
    actions = list(R["CYCLE"]) * 4
    actions.insert(16, "graph-chunk512")
    return actions


def audit(record, fresh):
    require(len(record["rounds"]) == 3, "missing round")
    prev = [0] * 4
    rows = []
    for i, cycle in enumerate(record["rounds"]):
        run = cycle["run"]
        require(
            cycle["index"] == i and run["pid"] == record["pid"] and cycle["start"] == prev,
            "discontinuous lifecycle",
        )
        ledger(prev, cycle["end"], fresh["graph-prompt"]["arena_bytes"])
        prev = cycle["end"]
        require(run["arena_bytes"] == fresh["graph-prompt"]["arena_bytes"], "arena drift")
        R["telemetry"](run)
        R["reset"](run["initial"])
        free = []
        for j, (name, row) in enumerate(zip(plan(i), run["requests"], strict=True)):
            require(row["action"] == name and row["seq"] == j, "request order")
            R["reset"](row["reset"])
            R["same"](fresh[name], row["result"])
            free.append(row["free"])
        require(
            all(
                type(x) is int and x > 0
                for x in [run["before"], run["resident"], run["after_release"], *free]
            ),
            "missing memory",
        )
        rows.append(
            {
                "requests": len(free),
                "before": run["before"],
                "loaded": run["resident"],
                "min": min(free),
                "max": max(free),
                "last": free[-1],
                "released": run["after_release"],
                "ledger": prev,
            }
        )
    return rows


def main(exe, src, out):
    require(
        out.is_absolute() and not out.resolve().is_relative_to(R["G"]["ROOT"]), "external output only"
    )
    out.mkdir()
    pin = sha(exe.read_bytes())
    raw = (src / "capture.json").read_bytes()
    cap = json.loads(raw)
    require(cap["exe"] == pin, "stale capture")
    ids = [x["id"] for x in cap["inventory"]["devices"] if x["cc"] == [7, 5]]
    require(len(ids) == len(set(ids)) == 2, "devices")
    reports = []
    prior = {}
    for i, gpu in enumerate(ids):
        folder = out / str(i)
        folder.mkdir()
        fresh = {}
        pins = {}
        name = "graph-chunk512"
        file = f"{i}-{name}.bin"
        jobs = [
            j for j in cap["jobs"] if j["device"] == gpu and j["file"] == file and j["action"] == name
        ]
        require(len(jobs) == 1, "long control")
        fresh[name], _ = M["parse"]((src / file).read_bytes(), name, jobs[0])
        pins[name] = jobs[0]["sha"]
        for action in R["CYCLE"]:
            fresh[action], pins[action] = R["run"](exe, gpu, action, folder)
        if i:
            for action in fresh:
                R["same"](prior[action], fresh[action])
        prior = fresh
        record, pins["graph-reload"] = R["run"](exe, gpu, "graph-reload", folder)
        rows = audit(record, fresh)
        reports.append({"gpu": gpu, "pid": record["pid"], "pins": pins, "rounds": rows})
        print("PASS", gpu, rows, flush=True)
    require(
        sha(exe.read_bytes()) == pin and sha((src / "capture.json").read_bytes()) == sha(raw),
        "changed evidence",
    )
    with (out / "report.json").open("x") as f:
        json.dump(
            {
                "lab": pin,
                "capture": sha(raw),
                "scope": "bounded-reload",
                "reports": reports,
                "t03": False,
                "release": False,
            },
            f,
            indent=2,
            allow_nan=False,
        )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
