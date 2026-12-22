"""Offline post-exit audit of two Tiny schema-1 verification runs, not a release gate."""

import _winapi as win
import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

MODEL = "74bfd7f35cdb65070ed6c61a334c56d3e4fc4e198c0ef1f3f853234771e39805"
CSV = "8ab6dc1eb8ac6b3cc2b2fd7f95b88b3a40eb24a8c73782d9f2b4a8f8dd5dc275"
SOURCES = [
    "d864ee062748b00ce306055bacb6abb1f9eee2d4d2d47e44cd2493c27b621c81",
    "fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc",
    "0a43fc910c88c8761276cb09a8127961a1a621f1e698a890ba714f163e7f436f",
]
FILES = ["diff.json", "events.jsonl", "inventory.csv", "manifest.json", "result.json"]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def read(path):
    require(
        path.is_file() and not any(p.is_symlink() or p.is_junction() for p in (path, *path.parents)),
        "not a regular evidence file",
    )
    with path.open("rb") as f:
        data = f.read((16 << 20) + 1)
    require(len(data) <= 16 << 20, "over budget")
    return data


def parse(raw):
    return json.loads(raw, object_pairs_hook=unique)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def u64(n):
    return n.to_bytes(8, "little")


def encode(x):
    if type(x) is int:
        tag, b = 2, u64(x)
    elif isinstance(x, str):
        tag, b = 4, x.encode()
    elif isinstance(x, bytes):
        tag, b = 5, x
    elif isinstance(x, list):
        tag, b = 7, u64(len(x)) + b"".join(map(encode, x))
    else:
        tag, b = 8, u64(len(x)) + b"".join(encode(k) + encode(x[k]) for k in sorted(x))
    return bytes([tag]) + u64(len(b)) + b


def identity(exe):
    spec = {
        "cases": ["tiny-verify"],
        "drain_ms": 5000,
        "output_bytes": 16 << 20,
        "timeout_ms": 120000,
        "variant": "source",
        "repetitions": 1,
        "expected": "PASS",
    }
    contract = {"target": "x86_64-pc-windows-msvc", "devices": []}
    parts = [
        bytes.fromhex(MODEL),
        hashlib.sha256(encode(spec)).digest(),
        bytes.fromhex(exe),
        hashlib.sha256(encode(contract)).digest(),
    ]
    return digest(encode([1, "verify", "tiny-qwen4-v1", *parts]))


def inventory(raw):
    require(digest(raw) == CSV, "unrecognized CSV")
    rows = list(csv.DictReader(raw.decode().splitlines()))
    kinds = Counter(r["dtype"] for r in rows)
    roles = Counter(r["role"] for r in rows)
    require(
        len({r["source_key"] for r in rows}) == len(rows) == 398
        and kinds == {"BF16": 395, "I64": 3}
        and roles == {"text": 334, "vision": 33, "mtp": 31},
        "inventory counts",
    )
    end = 52600
    for r in rows:
        require(int(r["start_byte"]) == end < int(r["end_byte"]), "noncontiguous inventory")
        end = int(r["end_byte"])
    require(end == 10944512, "missing tail")
    return end - 52600


def inspect(root, name, sid, exe, suite):
    watch = root / "watch"
    w = parse(read(watch / (name + ".json")))
    require(
        type(w["exit"]) is int
        and w["exit"] == 0
        and w["timed_out"] is False
        and type(w["pid"]) is int
        and w["pid"] > 0
        and type(w["elapsed_ms"]) is int
        and 0 <= w["elapsed_ms"] < 130000
        and type(w.get("deadline_ms")) is int
        and w["deadline_ms"] == 130000
        and w.get("kill_requested") is False
        and w.get("exit_confirmed") is True
        and w.get("streams_closed") is True
        and w.get("outcome") == "EXITED",
        "invalid monitor",
    )
    stdout = read(watch / (name + ".stdout"))
    require(
        w.get("binary") == exe.upper()
        and w.get("suite") == suite.upper()
        and w.get("stdout") == digest(stdout).upper(),
        "unbound monitor inputs or stdout",
    )
    receipt = parse(stdout)
    run = receipt["run_id"]
    batch = receipt["batch_id"]
    require(
        re.fullmatch(r"r-[a-f0-9]+-" + format(w["pid"], "x"), run) and batch == "b" + run[1:],
        "wrong process",
    )
    keys = {"suite_id": sid, "case_id": "tiny-verify", "variant_id": "source", "batch_id": batch}
    variant = root / name / sid / "tiny-verify" / "source"
    folder = variant / run
    raw = read(variant / "batches" / batch / "batch.complete.json")
    require(digest(raw) == receipt["batch_sha256"], "batch seal")
    runraw = read(folder / "run.complete.json")
    seal = parse(runraw)
    require(
        parse(raw)
        == {
            **keys,
            "status": "PASS",
            "attempt": 1,
            "upstream": [],
            "runs": [{"run_id": run, "sha256": digest(runraw)}],
        },
        "batch contents",
    )
    keys["run_id"] = run
    data = {k: read(folder / k) for k in FILES}
    items = [{"name": k, "bytes": len(v), "sha256": digest(v)} for k, v in data.items()]
    require(seal == {**keys, "files": items, "status": "PASS"}, "run seal")
    m = parse(data["manifest.json"])
    result = parse(data["result.json"])
    mode = m["model_root_mode"]
    require(
        mode in ("default", "models-root", "directory")
        and all(
            m.get(k) == v
            for k, v in {
                **keys,
                "executable_sha256": exe,
                "source_suite_sha256": suite,
                "profile": "tiny-qwen4-v1",
                "schema": 1,
                "scope": "verify",
                "attempt": 1,
                "expected_model_id": MODEL,
                "verify_timeout_ms": 120000,
                "verify_drain_ms": 5000,
                "output_limit": 16 << 20,
            }.items()
        ),
        "manifest",
    )
    # Python considers False and integer zero equal. An exit code must stay an integer.
    expected_receipt = {**keys, "batch_sha256": digest(raw), "result": result}
    require(
        json.dumps(receipt, sort_keys=True, allow_nan=False)
        == json.dumps(expected_receipt, sort_keys=True, allow_nan=False),
        "stdout mismatch",
    )
    require(
        type(result["inner_exit"]) is int
        and type(result["outer_exit"]) is int
        and all(type(v) is int for v in result["cleanup"].values()),
        "invalid exit or cleanup type",
    )
    counts = dict.fromkeys(["input_handles", "pending_cancels", "pending_reads", "source_leases"], 0)
    expected = {
        "sha256": CSV,
        "source_sha256": SOURCES,
        "tensors": 398,
        "text": 334,
        "mtp": 31,
        "vision": 33,
        "bf16": 395,
        "i64": 3,
    }
    ms = result["verify_ms"]
    require(type(ms) is int and 0 <= ms <= w["elapsed_ms"], "invalid timing")
    require(
        result
        == {
            "status": "PASS",
            "error": None,
            "model_id": MODEL,
            "expected_model_id": MODEL,
            "inventory": expected,
            "inner_exit": 0,
            "outer_exit": 0,
            "version": m["version"],
            "verify_ms": ms,
            "cleanup": counts,
        },
        "invalid result",
    )
    require(parse(data["diff.json"]) == {"first_difference": None}, "first difference")
    require(
        [parse(line) for line in data["events.jsonl"].splitlines()]
        == [
            {"event": "verify_start", "ms": 0, "run_id": run},
            {"event": "verify_end", "ms": ms, "status": "PASS"},
            {"event": "source_cleanup", "ms": ms, "counts": counts},
        ],
        "events",
    )
    return {
        "run": run,
        "batch": batch,
        "seal": digest(raw),
        "mode": mode,
        "version": m["version"],
        "bytes": inventory(data["inventory.csv"]),
    }


def audit(root, suite, exe):
    binary = digest(read(exe))
    source = digest(read(suite))
    sid = identity(binary)
    names = ("t00-001", "t00-002")

    def check_revocations():
        for name in names:
            for suffix in (".revoked.json", ".revoked.json.tmp"):
                try:
                    (root / "watch" / (name + suffix)).lstat()
                except FileNotFoundError:
                    continue
                raise ValueError("revoked or pending revocation: " + name)

    with ExitStack() as locked:
        for name in names:
            marker = root / name / ".writer"
            require(
                marker.is_file() and not marker.is_symlink() and not marker.parent.is_junction(),
                "missing writer marker",
            )
            # GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING. Hold both through the final check.
            handle = win.CreateFile(str(marker), 0x80000000, 1, 0, 3, 0, 0)
            locked.callback(win.CloseHandle, handle)
        check_revocations()
        a, b = [inspect(root, n, sid, binary, source) for n in names]
        check_revocations()
    require(
        a["run"] != b["run"]
        and a["batch"] != b["batch"]
        and a["mode"] == b["mode"]
        and a["version"] == b["version"],
        "not an independent pair",
    )
    return {"suite_id": sid, "model_id": MODEL, "exe": binary, "bytes": a["bytes"], "runs": [a, b]}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "suite", "exe"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    print(json.dumps(audit(args.root, args.suite, args.exe)))
