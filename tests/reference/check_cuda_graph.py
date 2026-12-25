"""Opt-in graph-one: compare without sending any reference operands to the lab."""

import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

VERSION = "0.2.8-dev.48.4"
PARENT = "18dbc52c20b9c933bdd71c076f6445d90d56daf8f85fbd7c9a7b3d94c0ef2db5"
REF = "72c6dc040ce0eac66e89877aca2b133da627c0e4643045582933dc8c85222938"
ROOT = Path(__file__).resolve().parents[2]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def load(base):
    old = base / "v028d21-3223aa93"
    raw = (old / "workspace.json").read_bytes()
    require(sha(raw) == PARENT, "wrong preflight")
    proof = json.loads(raw)
    require(proof["workspace"] == "PASS" and proof["policy"]["graph"] is False, "unexpected scope")
    for k, h in proof["reports"].items():
        require(sha((old / k).read_bytes()) == h, "old evidence changed")
    refs = {}
    for mode in ["native", "stable"]:
        raw = (base / "close-v0133-01/refs" / mode / "a" / mode / "one-0.npz").read_bytes()
        require(sha(raw) == REF, "changed reference")
        with np.load(io.BytesIO(raw), allow_pickle=False) as f:
            refs[mode] = {k: f[k] for k in f.files}
    return refs


def layout(visible=1):
    require(type(visible) is int and 1 <= visible <= 8, "visible rows")
    fields = {"ple_rows": 16}
    for i in range(8):
        for k in [
            "attention_input",
            "attention_output",
            "mlp_input",
            "experts",
            "weights",
            "mlp_output",
            "residual",
        ]:
            fields[f"{i}_{k}"] = 32 if k == "residual" else 8
        if i in (3, 7):
            fields[f"{i}_selected_rows"] = visible
    fields.update(hidden=8, logits=248320)
    return fields


def state_pin(value):
    require(
        isinstance(value, str)
        and len(value) == 64
        and set(value) <= set("0123456789abcdef")
        and value != "0" * 64,
        "missing state digest",
    )
    return value


def compare(actual, expected, visible=1):
    require(set(actual) == set(layout()), "coverage")
    peaks = {}
    for side in "ab":
        for key, got in actual.items():
            ref = expected[side + "_" + key]
            if key.endswith("_selected_rows"):
                # As in compare.py, upstream emits ranked groups; device must emit chronological rows.
                ref = np.sort(ref[ref >= 0])
                require(np.array_equal(got, np.arange(visible)), key + " noncausal or duplicate")
            require(
                got.shape == ref.shape == (layout(visible)[key],)
                and np.isfinite(got).all()
                and np.isfinite(ref).all(),
                key + " shape/nonfinite",
            )
            diff = np.abs(got.astype("f8") - ref.astype("f8"))
            exact = key.endswith(("rows", "experts"))
            bad = diff > (0 if exact else 1e-5 + 1e-5 * np.abs(ref.astype("f8")))
            if bad.any():
                i = int(np.flatnonzero(bad)[0])
                raise ValueError(f"{side} {key} {i}: {got[i]} != {ref[i]} max={diff.max()}")
            peaks[key] = max(peaks.get(key, 0), float(diff.max()))
    return peaks


def main(exe, base, out):
    require(out.is_absolute() and not out.resolve().is_relative_to(ROOT), "external evidence required")
    out.mkdir()
    refs = load(base)
    pin = sha(exe.read_bytes())

    def run(*args):
        return subprocess.run(
            [exe, *args], cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True, timeout=120
        )

    ids = [d["id"] for d in json.loads(run("list").stdout)["devices"] if d["cc"] == [7, 5]]
    require(len(set(ids)) == len(ids) == 2, "expected two cards")
    first = None
    reports = []
    size = sum(layout().values()) * 4
    for gpu in ids:
        for action in ("graph-one", "graph-retry"):
            p = run(action, gpu)
            require(p.returncode == 0, p.stderr.decode(errors="replace"))
            require(len(p.stdout) > size, "missing trace")
            row = json.loads(p.stdout[size:])
            info = row["result"]
            require(
                row["version"] == VERSION
                and row["device"] == gpu
                and row["action"] == action
                and row["context_released"] is True,
                "identity",
            )
            require(
                info["input"] == 42
                and info["layers"] == 8
                and info["position"] == 1
                and info["rollback"] == (action == "graph-retry")
                and info["fallback"] is False,
                "graph scope",
            )
            trace = {}
            offset = 0
            for k, n in layout().items():
                trace[k] = np.frombuffer(p.stdout, dtype="<f4", count=n, offset=offset)
                offset += n * 4
            peaks = {m: compare(trace, ref) for m, ref in refs.items()}
            require(info["id"] == int(trace["logits"].argmax()) == 14510, "wrong prediction")
            digest = sha(p.stdout[:size])
            require(info["trace"] == digest, "trace digest")
            pair = (digest, state_pin(info["state"]), state_pin(info["cubin"]))
            first = first or pair
            require(first == pair, "retry or device changed state")
            with (out / f"{len(reports)}-{action}.f32").open("xb") as f:
                f.write(p.stdout[:size])
            reports.append({"receipt": row, "peaks": peaks})
            print("PASS", gpu, action, info["id"], max(peaks["stable"].values()), flush=True)
    require(sha(exe.read_bytes()) == pin, "binary changed")
    load(base)
    with (out / "report.json").open("x") as f:
        json.dump(
            {
                "lab": pin,
                "prior": PARENT,
                "reference": REF,
                "reports": reports,
                "t03": False,
                "release": False,
            },
            f,
            indent=2,
            allow_nan=False,
        )
    print("PASS", len(reports), sha((out / "report.json").read_bytes()))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))