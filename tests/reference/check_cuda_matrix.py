"""Check both selectors independently. Retain divergent steps, never relabel them PASS."""

import io
import json
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = runpy.run_path(str(HERE / "check_cuda_decode.py"))
G = D["G"]
require, sha = D["require"], D["sha"]
ACTIONS = runpy.run_path(str(HERE / "run_cuda_matrix.py"))["ACTIONS"]
LONG = [
    4,
    5,
    9,
    10,
    39,
    255,
    256,
    257,
    511,
    512,
    513,
    2047,
    2048,
    2049,
    2050,
    2051,
    2052,
    2053,
    4096,
    4223,
]


def width(n):
    require(type(n) is int and 1 <= n <= 4224, "prefix bounds")
    return min(n // 4, 512) * 4 + n % 4


def causal(a, n):
    require(
        a.shape == (width(n),)
        and np.isfinite(a).all()
        and np.all(a == np.floor(a))
        and np.all((a >= 0) & (a < n))
        and np.all(a[1:] > a[:-1]),
        "invalid row order",
    )
    full = width(n) - n % 4
    groups = a[:full].reshape(-1, 4)
    require(
        np.all(groups[:, 0] % 4 == 0)
        and np.all(groups == groups[:, :1] + np.arange(4))
        and np.array_equal(a[full:], np.arange(n - n % 4, n)),
        "incomplete group or tail",
    )


def check_scores(x, y):
    a, b = np.asarray(x, dtype="f8"), np.asarray(y, dtype="f8")
    require(
        a.shape == b.shape
        and np.isfinite(a).all()
        and np.isfinite(b).all()
        and np.all(np.abs(a - b) <= 1e-5 + 1e-5 * np.abs(b)),
        "scores",
    )


def layout(n):
    fields = G["layout"]()
    for k in ("3_selected_rows", "7_selected_rows"):
        fields[k] = width(n)
    return fields


def schedule(action):
    rule = {
        "graph-long": (4096, 128),
        "graph-eight": (1, 8),
        "graph-ple": (3, 8),
        "graph-separator": (3, 1),
        "graph-other-stop": (3, 1),
        "graph-bounds": (2, 1),
        "graph-prompt": (32, 8),
    }
    n, k = rule[action]
    prompt = {
        "graph-ple": [7, 0, 42],
        "graph-other-stop": [7, 248046, 42],
        "graph-bounds": [0, 248319],
        "graph-separator": [7, 248044, 42],
    }.get(action, [(17 * i + 42) % 8192 for i in range(n)])
    return prompt, k, LONG if action == "graph-long" else list(range(n, n + k))


CHUNKS = {"graph-chunk127": 127, "graph-chunk512": 512}


def check_spans(r, length, size):
    ends = r["prefill_commits"]
    require(
        type(r["chunk"]) is int
        and r["chunk"] == size
        and all(type(v) is int for v in ends)
        and ends == [*range(size, length, size), length],
        "wrong commit boundaries",
    )


def parse(raw, action, job):
    prompt, count, points = schedule("graph-long" if action in CHUNKS else action)
    end = len(prompt) + count - 1
    size = 4 * sum(sum(layout(n).values()) for n in points)
    require(len(raw) > size and sha(raw) == job["sha"], "incomplete output")
    receipt = json.loads(raw[size:])
    r = receipt["result"]
    check_spans(r, len(prompt), CHUNKS.get(action, 1))
    retry = job["action"] == "graph-long-retry"
    require(
        receipt["device"] == job["device"]
        and receipt["version"] == G["VERSION"]
        and receipt["action"] == job["action"]
        and receipt["context_released"] is True,
        "identity",
    )
    require(
        r["position"] == r["steps"] == end
        and r["sampled"] == points
        and r["layers"] == 8
        and r["reason"] == "limit"
        and r["fallback"] is False
        and r["feedback"] == "device",
        "schedule",
    )
    require(r["rollback"] is retry and r["retry_at"] == (4159 if retry else None), "retry mismatch")
    ids = r["generated"]
    require(
        len(ids) == len(r["scores"]) == count
        and all(type(i) is int and 0 <= i < 248320 and i not in (248044, 248046) for i in ids),
        "invalid IDs",
    )
    require(
        r["consumed"] == prompt + ids[:-1]
        and r["prompt_len"] == len(prompt)
        and r["input"] == prompt[0]
        and r["id"] == ids[-1],
        "feedback",
    )
    require(
        len(set(r["states"])) == len(r["states"]) == len(points)
        and r["state"] == r["states"][-1]
        and r["trace"] == sha(raw[:size]),
        "snapshot",
    )
    for h in r["states"] + [r["cubin"]]:
        G["state_pin"](h)
    require(
        [x[0] for x in r["memory"]] == sorted({1, end, *range(512, end + 1, 512)})
        and all(free > 0 for _, free in r["memory"]),
        "telemetry",
    )
    samples = {}
    offset = 0
    for n in points:
        fields = {}
        for k, len_ in layout(n).items():
            a = np.frombuffer(raw, "<f4", len_, offset)
            offset += len_ * 4
            require(np.isfinite(a).all(), f"nonfinite {n} {k}")
            if k.endswith("selected_rows"):
                causal(a, n)
            fields[k] = a
        if n >= len(prompt):
            step = n - len(prompt)
            require(int(fields["logits"].argmax()) == ids[step], "argmax mismatch")
            check_scores([float(fields["logits"][ids[step]])], [r["scores"][step]])
        samples[n] = fields
    require(offset == size, "trace mismatch")
    return r, samples


def compare(c, ref, action, r, actual):
    failures = []
    counts = {}
    n = len(c["prompt"]) + max(0, len(c["generated"]) - 1)
    if r["consumed"][:n] != c["prompt"] + c["generated"][:-1]:
        failures.append("prefix")
    if c["generated"]:
        k = len(c["generated"])
        if r["generated"][:k] != c["generated"]:
            failures.append("generation")
        try:
            check_scores(r["scores"][:k], c["scores"])
        except ValueError:
            failures.append("scores")
    if int(actual["logits"].argmax()) != c["next_id"]:
        failures.append("next_id")
    peak = 0.0
    logits = 0.0
    for key, a in actual.items():
        for side in "ab":
            b = ref[side + "_" + key]
            if key.endswith("selected_rows"):
                b = np.sort(b[b >= 0])
            require(a.shape == b.shape and np.isfinite(b).all(), key + " reference layout")
            d = np.abs(a.astype("f8") - b.astype("f8"))
            peak = max(peak, float(d.max()))
            if key == "logits":
                logits = max(logits, float(d.max()))
            bad = d > (0 if key.endswith(("rows", "experts")) else 1e-5 + 1e-5 * np.abs(b.astype("f8")))
            if bad.any():
                label = side + "_" + key
                first = int(np.flatnonzero(bad)[0])
                failures.append(label)
                counts[label] = [first, int(bad.sum()), float(a[first]), float(b[first])]
    return {
        "file": c["file"],
        "action": action,
        "position": n,
        "max_abs": peak,
        "max_logits": logits,
        "failures": failures,
        "details": counts,
    }


EQUAL = ("trace", "states", "cubin", "generated", "scores", "consumed", "sampled", "arena_bytes")


def check_pair(normal, retry):
    require(
        normal["rollback"] is False
        and normal["retry_at"] is None
        and retry["rollback"] is True
        and retry["retry_at"] == 4159,
        "missing control",
    )
    for key in EQUAL:
        require(normal[key] == retry[key], "retry changed " + key)
    a, b = normal["boundary"], retry["boundary"]
    require(
        a["discard"] is None and b["position"] == 4159 and b["input"] == normal["consumed"][4159],
        "wrong boundary",
    )
    for key in ("position", "input", "before", "restored", "committed"):
        require(a[key] == b[key], "boundary changed " + key)
    d = b["discard"]
    require(d["layers"] == 4 and d["position"] == 4159, "wrong partial commit")
    for pin in (b["before"], b["committed"], d["dirty"]):
        G["state_pin"](pin)
    require(
        b["before"] == d["live"] == b["restored"]
        and len({b["before"], d["dirty"], b["committed"]}) == 3,
        "rollback state",
    )


def main(exe, base, src, out):
    require(out.is_absolute() and not out.resolve().is_relative_to(G["ROOT"]), "external output")
    out.mkdir()
    cap = json.loads((src / "capture.json").read_bytes())
    require(cap["exe"] == sha(exe.read_bytes()), "build changed")
    D["load"](base)
    ids = [d["id"] for d in cap["inventory"]["devices"] if d["cc"] == [7, 5]]
    require(len(set(ids)) == len(ids) == 2 and len(cap["jobs"]) == 2 * len(ACTIONS), "inventory")
    traces = {}
    meta = {}
    cross = []
    for i, gpu in enumerate(ids):
        for j, action in enumerate(ACTIONS):
            job = cap["jobs"][i * len(ACTIONS) + j]
            file = f"{i}-{action}.bin"
            require(
                job["device"] == gpu and job["file"] == file and job["action"] == action,
                "capture order",
            )
            r, items = parse((src / file).read_bytes(), action.removesuffix("-retry"), job)
            meta[file] = r
            if not i:
                traces[action] = (r, items)
            else:
                old = traces[action][0]
                for key in (*EQUAL, "boundary"):
                    if old[key] != r[key]:
                        cross.append([action, key])
        check_pair(meta[f"{i}-graph-long.bin"], meta[f"{i}-graph-long-retry.bin"])
        baseline = meta[f"{i}-graph-long.bin"]
        for variant in CHUNKS:
            candidate = meta[f"{i}-{variant}.bin"]
            for key in (*EQUAL, "boundary"):
                require(candidate[key] == baseline[key], f"{variant} changed {key}")
    report = {
        "chunk_sizes": [1, *CHUNKS.values()],
        "paired_devices": ids,
        "lab": cap["exe"],
        "capture": sha((src / "capture.json").read_bytes()),
        "cross": cross,
        "devices": ids,
        "runs": meta,
        "modes": {},
        "release": False,
        "t03": False,
    }
    for mode, pin in D["PINS"].items():
        folder = base / "close-v0133-01/refs" / mode / "a" / mode
        raw = (folder / "reference.json").read_bytes()
        require(sha(raw) == pin, "reference manifest")
        results = []
        for c in json.loads(raw)["cases"]:
            name = c["name"]
            action = {
                "one": "graph-eight",
                "greedy-one": "graph-eight",
                "ple": "graph-ple",
                "greedy-ple": "graph-ple",
                "separator": "graph-separator",
                "other-stop": "graph-other-stop",
                "bounds": "graph-bounds",
                "prompt": "graph-prompt",
                "greedy": "graph-prompt",
            }.get(name, "graph-long")
            r, items = traces[action]
            n = len(c["prompt"]) + max(0, len(c["generated"]) - 1)
            raw = (folder / c["file"]).read_bytes()
            require(sha(raw) == c["sha256"], "reference tensor")
            with np.load(io.BytesIO(raw), allow_pickle=False) as ref:
                results.append(compare(c, ref, action, r, items[n]))
        require(len({x["file"] for x in results}) == len(results) == 50, "coverage")
        failed = [x["file"] for x in results if x["failures"]]
        report["modes"][mode] = {"rows": results, "failed": failed, "passed": 50 - len(failed)}
        print(mode, 50 - len(failed), failed)
    require(sha(exe.read_bytes()) == cap["exe"], "changed exe")
    with (out / "report.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print("cross", cross, sha((out / "report.json").read_bytes()))
    return int(bool(cross or any(m["failed"] for m in report["modes"].values())))


if __name__ == "__main__":
    raise SystemExit(main(*map(Path, sys.argv[1:])))
