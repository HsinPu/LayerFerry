"""Same-context isolation against fresh process controls; external free memory is telemetry."""

import json
import runpy
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

M = runpy.run_path(str(Path(__file__).with_name("check_cuda_matrix.py")))
G = M["G"]
require, sha = M["require"], M["sha"]
CYCLE = (
    "graph-prompt",
    "graph-stop44-1",
    "graph-eight-retry",
    "graph-ple",
    "graph-stop46-4",
    "graph-one",
    "graph-stop44-8",
    "graph-bounds",
)
POINTS = ((32, 8), (32, 1), (1, 8), (3, 8), (32, 4), (1, 1), (32, 8), (2, 1))


@lru_cache(maxsize=1)
def clean():
    state = 6 * (1536 + 8192) * 4 + 2 * 4224 * 416 * 4 + 9 * 32 * 4 + 8
    scratch = sum((32, 32, 8, 13376, 40539, 3644, 248321)) * 4
    return sha(bytes(state)), sha(b"\xff" * scratch), sha(b"\xff" * (148 + 68))


def reset(row):
    state, scratch, feedback = clean()
    require(
        type(row["cursor"]) is int
        and row
        == {"cursor": 0, "live": state, "private": state, "scratch": scratch, "feedback": feedback},
        "request residue",
    )


def same(a, b):
    def stable(row):
        return json.dumps(
            {k: v for k, v in row.items() if k != "memory"}, sort_keys=True, allow_nan=False
        )

    require(stable(a) == stable(b), "different from fresh process")


def run(exe, gpu, action, out):
    with subprocess.Popen(
        [exe, action, gpu], cwd=G["ROOT"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE
    ) as child:
        try:
            raw, _ = child.communicate(timeout=600)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
            raise
        require(child.returncode == 0, action + " exit")
        pid = child.pid
    path = out / (action + ".bin")
    with path.open("xb") as f:
        f.write(raw)
    require(sha(path.read_bytes()) == sha(raw), "capture mismatch")
    size = 0
    if action in CYCLE:
        n, k = POINTS[CYCLE.index(action)]
        size = 4 * sum(sum(M["layout"](i).values()) for i in range(n, n + k))
    receipt = json.loads(raw[size:])
    r = receipt["result"]
    require(
        receipt["device"] == gpu
        and receipt["action"] == action
        and receipt["version"] == G["VERSION"]
        and receipt["context_released"] is True,
        "identity",
    )
    if action in CYCLE:
        require(
            r["trace"] == sha(raw[:size])
            and r["position"] == n + k - 1
            and len(r["generated"]) == k
            and r["fallback"] is False,
            "fresh result",
        )
        require(
            r["reason"] == ("stop" if action.startswith("graph-stop") else "limit")
            and r["rollback"] is (action == "graph-eight-retry"),
            "wrong workload",
        )
    else:
        require(r["pid"] == pid, "wrong process")
    return r, sha(raw)


def telemetry(row):
    a = row["admission"]
    require(
        row["before"] == a["driver_free"] and a["ceiling"] == min(a["driver_free"], a["nvml_free"]),
        "mixed memory sources",
    )


def main(exe, out):
    require(out.is_absolute() and not out.resolve().is_relative_to(G["ROOT"]), "external output only")
    out.mkdir()
    pin = sha(exe.read_bytes())
    inventory = json.loads(subprocess.check_output([exe, "list"], cwd=G["ROOT"], timeout=30))
    ids = [d["id"] for d in inventory["devices"] if d["cc"] == [7, 5]]
    require(len(set(ids)) == len(ids) == 2, "two cards required")
    reports = []
    prior = {}
    for i, gpu in enumerate(ids):
        folder = out / str(i)
        folder.mkdir()
        fresh = {}
        pins = {}
        for action in CYCLE:
            fresh[action], pins[action] = run(exe, gpu, action, folder)
            if i:
                same(prior[action], fresh[action])
        prior = fresh
        r, pins["graph-resident"] = run(exe, gpu, "graph-resident", folder)
        telemetry(r)
        reset(r["initial"])
        requests = r["requests"]
        require(
            len(requests) == 32 and r["arena_bytes"] == fresh[CYCLE[0]]["arena_bytes"],
            "resident workload",
        )
        for seq, row in enumerate(requests):
            action = CYCLE[seq % len(CYCLE)]
            require(row["seq"] == seq and row["action"] == action, "order")
            reset(row["reset"])
            same(row["result"], fresh[action])
        free = [row["free"] for row in requests]
        require(
            all(
                type(x) is int and x > 0
                for x in [*free, r["before"], r["resident"], r["after_release"]]
            ),
            "memory telemetry",
        )
        summary = {
            "gpu": gpu,
            "pid": r["pid"],
            "requests": len(requests),
            "files": pins,
            "arena_bytes": r["arena_bytes"],
            "before": r["before"],
            "resident": r["resident"],
            "after_release": r["after_release"],
            "min_free": min(free),
            "max_free": max(free),
            "first_free": free[0],
            "last_free": free[-1],
            "free": free,
        }
        reports.append(summary)
        print(
            "ISOLATION PASS",
            gpu,
            len(requests),
            free[0],
            free[-1],
            min(free),
            max(free),
            r["after_release"],
            flush=True,
        )
    require(sha(exe.read_bytes()) == pin, "changed lab")
    with (out / "report.json").open("x") as f:
        json.dump(
            {
                "lab": pin,
                "scope": "resident-isolation",
                "reports": reports,
                "t03": False,
                "release": False,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
