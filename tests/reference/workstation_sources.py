"""Only mutate private copies, never links into the model library."""

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

NAMES = ("config.json", "generation_config.json", "model.safetensors")


def digest(b):
    return hashlib.sha256(b).hexdigest()


def fixture(sources, kind):
    a = dict(sources)
    w = NAMES[-1]
    raw = a[w]
    if kind == "missing":
        del a[w]
    elif kind == "truncated":
        a[w] = raw[:-1]
    elif kind == "payload":
        a[w] = raw[:52880] + bytes([raw[52880] ^ 1]) + raw[52881:]
    elif kind == "axes":
        a[w] = raw[:52600].replace(b"[248320,8]", b"[8,248320]", 1) + raw[52600:]
    elif kind == "swap":
        a[NAMES[0]], a[NAMES[1]] = a[NAMES[1]], a[NAMES[0]]
    elif kind == "config":
        a[NAMES[0]] = a[NAMES[0]].replace(b"248320", b"248321", 1)
    elif kind == "generation":
        a[NAMES[1]] = a[NAMES[1]].replace(b"248044", b"248045", 1)
    if kind not in ("before", "after") and a == sources:
        raise ValueError("inactive fault")
    return a


def capture(exe, model, env):
    sources = {n: (model / n).read_bytes() for n in NAMES}
    rows = []
    with tempfile.TemporaryDirectory(dir=env["TEMP"]) as root:
        for kind in (
            "before",
            "missing",
            "truncated",
            "payload",
            "axes",
            "swap",
            "config",
            "generation",
            "after",
        ):
            folder = Path(root) / kind
            folder.mkdir()
            a = fixture(sources, kind)
            for n, b in a.items():
                with (folder / n).open("xb") as f:
                    f.write(b)
            r = subprocess.run(
                [exe, "tiny", "infer", "--model-dir", folder, "--ids", "42", "--max-new-tokens", "1"],
                capture_output=True,
                timeout=30,
                env=env,
                check=False,
            )
            if r.stdout and r.stderr:
                raise ValueError("partial result")
            rows.append(
                {
                    "case": kind,
                    "files": {n: digest((folder / n).read_bytes()) for n in a},
                    "exit": r.returncode,
                    "stdout": bool(r.stdout),
                    "body": json.loads(r.stdout or r.stderr),
                }
            )
    if any((model / n).read_bytes() != b for n, b in sources.items()):
        raise ValueError("source changed")
    return rows


def check(rows, model, p):
    codes = {
        "before": None,
        "missing": "MODEL_NOT_FOUND",
        "truncated": "INVALID_RANGE",
        "payload": "DIGEST_MISMATCH",
        "axes": "DIGEST_MISMATCH",
        "swap": "SHARD_MISMATCH",
        "config": "SHARD_MISMATCH",
        "generation": "DIGEST_MISMATCH",
        "after": None,
    }
    sources = {n: (model / n).read_bytes() for n in NAMES}
    for row, (kind, code) in zip(rows, codes.items(), strict=True):
        expected = {n: digest(b) for n, b in fixture(sources, kind).items()}
        body = row["body"]
        if row["case"] != kind or row["files"] != expected or row["stdout"] is not (code is None):
            raise ValueError("source identity")
        if code is None:
            if (
                row["exit"] != 0
                or body["model_id"] != p["expected_model_id"]
                or body["generated_ids"] != [14510]
                or body != rows[0]["body"]
            ):
                raise ValueError("clean retry")
        elif (
            row["exit"] != (3 if kind == "missing" else 1)
            or body["category"] != "MODEL"
            or body["code"] != code
            or "generated_ids" in body
        ):
            raise ValueError("wrong rejection: " + kind)
    return {"status": "PASS", "rejected": 7, "restored": True}
