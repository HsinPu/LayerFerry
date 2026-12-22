"""Separate Y03 cold/cached tie-only control, not a native qualification."""

import argparse
import runpy
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
Q = runpy.run_path(str(HERE / "qualify_y03.py"))
Y, W, R = Q["Y"], Q["W"], Q["R"]
Control = runpy.run_path(str(HERE / "native_ties.py"))["NativeControl"]


def run(out):
    scripts = Q["scripts"]()
    for name in ("native_ties.py", "check_tie_cache.py"):
        scripts[name] = R["sha"](HERE / name)
    writer = W["Writer"](out, "long")
    samples = Q["prefixes"]("long")
    checks = []
    cold = {}
    with closing(Y["Observer"](stable=False)) as engine:
        control = Control(engine.hf.select_topk_indices)
        with patch.object(engine.hf, "select_topk_indices", control):
            for n in samples:
                control.calls = 0
                cold[n] = engine.cold(n)
                if control.calls != 2:
                    raise ValueError("missing cold selector")
            for mode in ("long", "cut"):
                cache = None
                for start, end, points in Q["schedule"](mode):
                    control.start, control.calls = start, 0
                    rows, cache = engine.step(start, end, cache, points)
                    if control.calls != 2:
                        raise ValueError("missing cached selector")
                    for n in points:
                        if n not in cold:
                            continue
                        actual = rows[n]
                        if end == n:
                            actual = dict(actual, **R["state"](cache, n))
                        result = Y["compare"](actual, cold[n], n, state=end == n)
                        checks.append({"plan": mode, "end": end, "n": n, "state": end == n, **result})
    if [(x["plan"], x["n"]) for x in checks] != [(m, n) for m in ("long", "cut") for n in samples]:
        raise ValueError("missing cold comparison")
    ok = not any(x["errors"] for x in checks)
    report = {
        "status": "PASS" if ok else "FAIL",
        "selector": "native-boundary-control-v1",
        "checks": checks,
        "scripts": scripts,
        "changes": len(control.events),
    }
    writer.publish("report.json", W["encode"](report), 256 << 10, terminal=True)
    print(report["status"], len(checks), sum(x["state"] for x in checks), R["sha"](out / "report.json"))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
