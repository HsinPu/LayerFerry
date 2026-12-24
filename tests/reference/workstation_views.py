"""Independent Y06 source/CPU materialization check using the frozen CSV and raw payload."""

import csv
import hashlib
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, key):
    if not condition:
        raise ValueError("Y06 " + key)


def strides(shape, width):
    return [width * math.prod(shape[i + 1 :]) for i in range(len(shape))]


def expected(inventory):
    raw = (ROOT / "models/Tiny-Qwen4/model.safetensors").read_bytes()
    require(digest(raw) == "0a43fc910c88c8761276cb09a8127961a1a621f1e698a890ba714f163e7f436f", "source")
    cursor = 8 + int.from_bytes(raw[:8], "little")
    views = {}
    rows = list(csv.DictReader(inventory.splitlines()))
    for r in rows:
        key = r["source_key"]
        start = int(r["start_byte"])
        end = int(r["end_byte"])
        shape = list(map(int, r["shape"].split("x")))
        blob = raw[start:end]
        require(start == cursor and end > start and digest(blob) == r["sha256"], key)
        cursor = end
        if r["role"] != "text":
            continue
        transform = r["transform"]
        lookup = transform == "lookup_bf16"
        width = 8 if r["dtype"] == "I64" else 2
        require(len(blob) == math.prod(shape) * width and key not in views, key)
        offset = int(key.split("shard_")[1].split(".")[0]) * 144 if lookup else 0
        target = (
            blob if lookup or width == 8 else (np.frombuffer(blob, "<u2").astype("<u4") << 16).tobytes()
        )
        parts = []
        if transform in ("split_gate_up", "expert_down"):
            for i in range(32):
                for part in range(2 if transform == "split_gate_up" else 1):
                    pos = (i * 4096 + part * 2048) if transform == "split_gate_up" else i * 2048
                    parts.append([pos, pos * 2, digest(target[pos * 2 : pos * 2 + 4096])])
        views[key] = {
            "key": key,
            "source": [start, end],
            "shape": shape,
            "source_stride": strides(shape, width),
            "destination_stride": strides(shape, len(target) // math.prod(shape)),
            "transform": transform,
            "allocation": "ple_table" if lookup else key,
            "offset": offset,
            "bytes": len(target),
            "digest": digest(target),
            "parts": parts,
        }
    require(len(rows) == 398 and cursor == len(raw) and len(views) == 334, "coverage")
    return views


def compare(views, want):
    seen = set()
    shards = []
    for row in views:
        key = row["key"]
        require(key not in seen and row == want.get(key), key)
        seen.add(key)
        if row["allocation"] == "ple_table":
            shards.append(row["offset"])
    require(seen == set(want) and shards == list(range(0, 18432, 144)), "order or omission")


def check(data, plan):
    csv_text = (ROOT / "docs/tiny-qwen4-tensors.csv").read_bytes().replace(b"\r\n", b"\n")
    require(
        digest(csv_text) == plan["spec"]["inventory"] and data["inventory"] == csv_text.decode("ascii"),
        "inventory",
    )
    require(
        data["format"] == "safetensors"
        and data["stage"] == "cpu-load-before-transform"
        and data["model"] == plan["expected_model_id"]
        and data["layout"] == "187b93f87f0f385e50ce3fb097314923b8d9cc6f6219a1cce80c0b8c1fa0f0f9",
        "identity",
    )
    want = expected(data["inventory"])
    compare(data["views"], want)
    require(sum(v["bytes"] for v in want.values()) == data["resident"] == 19701912, "budget")
    return {
        "sources": 398,
        "active": len(want),
        "skipped": 398 - len(want),
        "parts": sum(len(x["parts"]) for x in want.values()),
        "bytes": data["resident"],
    }
