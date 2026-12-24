"""Y07 RAM PLE frozen stations, state carry and fault witnesses."""

import argparse
import json
import os
import runpy
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
H = runpy.run_path(str(HERE / "ple_ref.py"))
Q = runpy.run_path(str(HERE / "check_qsa.py"))
W, sha, SHAPES = H["W"], H["sha"], H["SHAPES"]
PLANS = {"isolated": [10], "chain": [10], "cut9": [9, 1], "cut3": [3, 3, 4], "swap": [10], "zero": [10]}
LIMITS = {"window": 248320, "rows": 9186, "bits": 65536}


def array(key, v):
    a = np.asarray(v)
    if a.shape != SHAPES[key] or a.dtype.kind not in "ifu" or not np.isfinite(a).all():
        raise ValueError(f"invalid {key}")
    if key in LIMITS:
        if any(type(x) is not int or not 0 <= x < LIMITS[key] for x in v):
            raise ValueError(f"bad integer {key}")
        return a
    if np.max(abs(a)) > float(np.finfo(np.float32).max):
        raise ValueError("FP32 overflow")
    return a.astype("<f4").astype("f8")


def prepare(root, digest):
    if not root.is_absolute() or root.is_symlink() or root.resolve().is_relative_to(H["N"]["ROOT"]):
        raise ValueError("external reference required")
    read = Q["read_sealed"]
    meta = json.loads(read(root / "reference.json", digest, 256 << 10))
    art = meta.pop("artifacts")
    peak = meta.pop("maxima")
    if meta != H["schema"]() or set(art) != {"rows.json"} or set(peak) != {"upstream", "fp64"}:
        raise ValueError("bad PLE manifest")
    blob = read(root / "rows.json", art["rows.json"]["sha256"], 1 << 20)
    data = json.loads(blob)
    if len(blob) != art["rows.json"]["bytes"] or set(data) != {"upstream", "formula"}:
        raise ValueError("bad PLE sources")
    tensor, table, _ = H["P"]["load"]()
    for source, rows in data.items():
        if len(rows) != 10:
            raise ValueError("incomplete rows")
        history = [np.zeros(32, np.float32) for _ in range(9)]
        for pos, row in enumerate(rows):
            x = array("output", row["x"]).astype(np.float32)
            if source == "formula" and not np.array_equal(
                x, H["N"]["formula"](np.arange(32) + 32 * pos)
            ):
                raise ValueError("bad F08")
            expected = H["formula"](tensor, table, x, pos, history, np.float32)
            if set(row["fields"]) != set(SHAPES) or any(
                not np.array_equal(array(k, row["fields"][k]), v) for k, v in expected.items()
            ):
                raise ValueError("inconsistent PLE reference")
    return data


def packet(rows, mode):
    frozen = None
    if mode == "isolated":
        frozen = []
        for i, r in enumerate(rows):
            operands = {k: v for k, v in r["fields"].items() if k not in ("history", "output")}
            operands["prior"] = (
                rows[i - 1]["fields"]["history"] if i else [[0.0] * 32 for _ in range(9)]
            )
            frozen.append(operands)
    return {"ids": H["IDS"], "mode": mode, "x": [r["x"] for r in rows], "frozen": frozen}


def decode(data, receipt):
    if len(data) > 1 << 20 or data.count(b"LFPLE1:") != 1:
        raise ValueError("missing or duplicate capture")
    result = json.loads(data.split(b"LFPLE1:")[1].split(b"\n", 1)[0])
    if result.get("receipt") != receipt:
        raise ValueError("bad PLE receipt")
    return result


def capture(exe, packet, workstation=False):
    target = "runtime::executor::diagnostics::ple::y07_ple_stream"
    blob = W["encode"](packet)
    p = subprocess.run(
        [str(exe), "lab", "y07", "ple"]
        if workstation
        else [str(exe), "--ignored", "--exact", target, "--nocapture"],
        cwd=H["N"]["ROOT"],
        input=blob,
        env={**os.environ, "LF_PLE_STREAM": "1"},
        stdout=subprocess.PIPE,
        timeout=90,
        check=True,
    )
    if workstation and (not p.stdout.startswith(b"LFPLE1:") or len(p.stdout.splitlines()) != 1):
        raise ValueError("bad ple frame")
    if not workstation and (target.encode() not in p.stdout or b"1 passed; 0 failed" not in p.stdout):
        raise ValueError("missing named PLE test")
    return decode(p.stdout, {"model": Q["MODEL_ID"], "layout": Q["LAYOUT"], "input": W["digest"](blob)})


def compare(actual, rows):
    first = None
    maxima = {}
    count = 0
    for pos, (got, r) in enumerate(zip(actual, rows, strict=True)):
        if set(got) != set(SHAPES):
            raise ValueError("incomplete frame")
        for key in SHAPES:
            a = array(key, got[key])
            b = array(key, r["fields"][key])
            delta = abs(a - b)
            count += a.size
            maxima[key] = max(maxima.get(key, 0.0), float(delta.max()))
            exact = key in LIMITS or key == "embedding"
            bad = np.argwhere(delta > (0 if exact else 1e-5 + 1e-5 * abs(b)))
            if len(bad) and first is None:
                ix = tuple(bad[0])
                first = {
                    "row": pos,
                    "field": key,
                    "index": list(map(int, ix)),
                    "actual": a[ix].item(),
                    "expected": b[ix].item(),
                }
    return {"first": first, "max_abs": maxima, "elements": int(count), "rows": len(actual)}


def zero_window(pos):
    # The injected separator cuts *both* previous IDs on the next step.
    recent = [248044, 248044]
    for token in H["IDS"][:pos]:
        recent = [248044, 248044] if token in (0, 248044) else [token, recent[0]]
    return [H["IDS"][pos] or 248044, *recent]


def fault(mode, first):
    expected = {"swap": (0, "bits"), "zero": (1, "window")}
    if not first or (first["row"], first["field"]) != expected[mode]:
        raise ValueError("unexpected first difference")


def run(root, digest, out, workstation=None):
    data = prepare(root, digest)
    if out.resolve().is_relative_to(root.resolve()):
        raise ValueError("separate candidate required")
    writer = W["Writer"](out, "short")
    exe, identity = Q["build"]() if workstation is None else (workstation, sha(workstation))
    stats = {}
    controls = {}
    heads = {}
    _, table, _ = H["P"]["load"]()
    swapped = table.copy()
    swapped[:144] = np.concatenate((table[72:144], table[:72]))
    for source, rows in data.items():
        baseline = None
        for mode, chunks in PLANS.items():
            case = source + "-" + mode
            result = capture(exe, packet(rows, mode), workstation is not None)
            if result["mode"] != mode or result["chunks"] != chunks:
                raise ValueError("bad PLE plan")
            writer.publish(case + ".json", W["encode"](result), 1 << 20)
            actual = result["rows"]
            detail = compare(actual, rows)
            if mode in ("swap", "zero"):
                fault(mode, detail["first"])
                for pos, row in enumerate(actual):
                    if mode == "swap":
                        if row["rows"] != rows[pos]["fields"]["rows"] or not np.array_equal(
                            row["bits"], swapped[row["rows"]]
                        ):
                            raise ValueError("wrong shard control")
                    elif row["window"] != zero_window(pos):
                        raise ValueError("wrong zero control")
                controls[case] = detail["first"]
                continue
            stats[case] = detail
            heads[case] = W["digest"](np.array(actual[2]["bits"], dtype="<u2").tobytes())
            if mode == "chain":
                baseline = W["encode"](actual)
            if mode in ("cut9", "cut3") and W["encode"](actual) != baseline:
                raise ValueError("different split history")
    if prepare(root, digest) != data or sha(exe) != identity:
        raise ValueError("changed run")
    for name, item in writer.files.items():
        Q["read_sealed"](out / name, item["sha256"], item["bytes"])
    passed = all(s["first"] is None for s in stats.values()) and set(heads.values()) == {H["HEAD"]}
    report = {
        "schema": "ple-cpu-v1",
        "status": "PASS" if passed else "FAIL",
        "reference": digest,
        ("workstation_exe" if workstation else "test_exe"): identity,
        "scripts": {k: sha(HERE / k) for k in ("check_ple_stages.py", "check_qsa.py", "qsa_ref.py")},
        "stats": stats,
        "heads": heads,
        "controls": controls,
        "artifacts": dict(writer.files),
    }
    writer.publish("report.json", W["encode"](report), 256 << 10, terminal=True)
    print(report["status"], len(stats), len(controls), sha(out / "report.json"))
    if not passed:
        raise SystemExit(str([s["first"] for s in stats.values()]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workstation", type=Path)
    args = p.parse_args()
    run(args.reference, args.sha256, args.out, args.workstation)
