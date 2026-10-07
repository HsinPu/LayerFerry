"""Read-only Nsight SQLite evidence: CPU expert NVTX envelopes vs device kernels.

Only CUPTI_ACTIVITY_KIND_KERNEL timestamps enter GPU compute time. CUDA runtime
API spans, memcpy and memset are excluded. Missing/unknown schema is explicitly
no evidence; host annotations alone never prove GPU work or overlap.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sqlite3

CPU_PREFIX = "LayerFerry CPU expert"
CPU_LABEL = re.compile(r"^LayerFerry CPU expert layer=(\d+) expert=(\d+)$")
MAX_EVENTS = 2_000_000


class NoEvidence(ValueError):
    pass


def merge_intervals(intervals):
    result = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        else:
            result.append((start, end))
    return result


def intersection_intervals(left, right):
    # Both inputs must already be unioned. Touching endpoints contribute zero.
    result, i, j = [], 0, 0
    while i < len(left) and j < len(right):
        start, end = max(left[i][0], right[j][0]), min(left[i][1], right[j][1])
        if start < end:
            result.append((start, end))
        if left[i][1] <= right[j][1]:
            i += 1
        else:
            j += 1
    return result


def _duration(intervals):
    return sum(end - start for start, end in intervals)


def _columns(connection, table):
    return {row[1] for row in connection.execute(f'PRAGMA table_info("{table}")')}


def _time(row):
    if type(row["start"]) is not int or type(row["end"]) is not int:
        raise NoEvidence("Unknown/non-integer timestamp representation; expected Nsight nanoseconds")
    if row["start"] < 0 or row["end"] <= row["start"]:
        raise NoEvidence("Malformed device or CPU range timestamps")
    return row["start"], row["end"]


def _rows(connection, query):
    cursor = connection.execute(query)
    result = []
    for row in cursor:
        if len(result) >= MAX_EVENTS:
            raise NoEvidence("Event limit exceeded; refusing truncated overlap evidence")
        result.append(dict(row))
    return result


def analyze(connection, *, sample_limit=24, pid=None):
    if not 1 <= sample_limit <= 100:
        raise ValueError("sample_limit must be in 1..100")
    connection.row_factory = sqlite3.Row
    tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    result = {"evidence_available": False, "overlap_measured": False, "overlap_observed": False,
        "reason": None, "timestamp_unit": "ns", "cpu_marker_prefix": CPU_PREFIX,
        "method": "Intersection of unioned CPU expert NVTX wall envelopes and same-process CUPTI device kernel intervals",
        "excluded_from_gpu_compute": ["CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"],
        "cpu_scope": "Host expert execute envelope; includes validation and native pool waiting, not per-core utilization",
        "trace_completeness_verified": False,
        "coverage_note": "Fractions describe recorded events only; this analysis cannot establish full kernel coverage",
        "capture_warnings": [], "capture_warning_count": 0,
        "diagnostic_schema_status": "absent", "export_metadata": {},
        "schema": {}, "samples": []}
    try:
        for table, required in (("NVTX_EVENTS", {"start", "end", "globalTid"}),
                                ("CUPTI_ACTIVITY_KIND_KERNEL", {"start", "end", "globalPid"})):
            if table not in tables:
                raise NoEvidence(f"Missing {table}; host API spans cannot substitute for device kernel evidence")
            columns = _columns(connection, table)
            result["schema"][table] = sorted(columns)
            missing = required - columns
            if missing:
                raise NoEvidence(f"Unknown {table} schema; missing {sorted(missing)}")
        nvtx_columns = set(result["schema"]["NVTX_EVENTS"])
        text, join = None, ""
        if "text" in nvtx_columns:
            text = "n.text"
        if "textId" in nvtx_columns and "StringIds" in tables:
            string_columns = _columns(connection, "StringIds")
            if {"id", "value"} <= string_columns:
                join = " LEFT JOIN StringIds s ON n.textId=s.id"
                text = "COALESCE(n.text,s.value)" if text else "s.value"
        if text is None:
            raise NoEvidence("Unknown NVTX text schema; no inline text or compatible StringIds lookup")
        nvtx = _rows(connection, f"SELECT n.rowid AS row_id,n.start,n.end,n.globalTid,{text} AS label FROM NVTX_EVENTS n{join} WHERE {text} LIKE 'LayerFerry CPU expert%' ORDER BY n.start")
        cpu = []
        incomplete = 0
        for row in nvtx:
            match = CPU_LABEL.fullmatch(row["label"] or "")
            if not match:
                continue
            if row["end"] is None:
                incomplete += 1
                continue
            _time(row)
            if type(row["globalTid"]) is not int:
                raise NoEvidence("Unknown NVTX serialized process/thread ID representation")
            row["globalPid"] = (row["globalTid"] >> 24) << 24
            row["pid"], row["tid"] = (row["globalTid"] >> 24) & 0xFFFFFF, row["globalTid"] & 0xFFFFFF
            row["layer"], row["expert_id"] = map(int, match.groups())
            if pid is None or row["pid"] == pid:
                cpu.append(row)
        result["incomplete_cpu_ranges"] = incomplete
        if incomplete:
            raise NoEvidence("Incomplete CPU expert ranges; capture may have ended before drain")
        if not cpu:
            raise NoEvidence("No completed LayerFerry CPU expert NVTX ranges")
        global_pids = {row["globalPid"] for row in cpu}
        if len(global_pids) != 1:
            raise NoEvidence("Multiple marked processes; select one with --pid before measuring overlap")
        kernel_columns = set(result["schema"]["CUPTI_ACTIVITY_KIND_KERNEL"])
        optional = [name for name in ("deviceId", "streamId", "correlationId", "shortName", "demangledName") if name in kernel_columns]
        selection = ",".join(["rowid AS row_id", "start", "end", "globalPid", *optional])
        kernels = _rows(connection, f"SELECT {selection} FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start")
        result["all_device_kernel_rows"] = len(kernels)
        relevant = []
        for row in kernels:
            if type(row["globalPid"]) is not int:
                raise NoEvidence("Unknown CUPTI serialized process ID representation")
            if row["globalPid"] not in global_pids:
                continue
            _time(row)
            relevant.append(row)
        if not relevant:
            raise NoEvidence("No same-process CUPTI device kernel rows; CUDA API/NVTX spans are insufficient")
        if "META_DATA_EXPORT" in tables and {"name", "value"} <= _columns(connection, "META_DATA_EXPORT"):
            # Windows export timestamps may contain locale bytes instead of
            # UTF-8. Only version/schema fields are needed for this evidence.
            result["export_metadata"] = dict(connection.execute("SELECT name,value FROM META_DATA_EXPORT WHERE name IN ('EXPORT_PRODUCT_NAME','EXPORT_PRODUCT_VERSION','EXPORT_SCHEMA_VERSION','EXPORT_PLATFORM','EXPORT_ARCH')"))
        if "DIAGNOSTIC_EVENT" in tables:
            diagnostic_columns = _columns(connection, "DIAGNOSTIC_EVENT")
            if {"severity", "text", "globalPid"} <= diagnostic_columns:
                result["diagnostic_schema_status"] = "recognized"
                warnings = _rows(connection, "SELECT rowid AS row_id,severity,text,globalPid FROM DIAGNOSTIC_EVENT WHERE severity>=2")
                warnings = [row for row in warnings if row["globalPid"] in global_pids]
                result["capture_warning_count"] = len(warnings)
                result["capture_warnings"] = warnings[:100]
            else:
                result["diagnostic_schema_status"] = "unrecognized; completeness remains unverified"
        # An exact process match uses the serialized ID, including the VM/HW bits.
        cpu_union = merge_intervals((_time(row) for row in cpu))
        gpu_union = merge_intervals((_time(row) for row in relevant))
        overlaps = intersection_intervals(cpu_union, gpu_union)
        cpu_ns, gpu_ns, overlap_ns = map(_duration, (cpu_union, gpu_union, overlaps))
        copies = 0
        if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables and "globalPid" in _columns(connection, "CUPTI_ACTIVITY_KIND_MEMCPY"):
            copies = sum(1 for row in connection.execute("SELECT globalPid FROM CUPTI_ACTIVITY_KIND_MEMCPY") if row[0] in global_pids)
        samples = []
        for host in cpu:
            for device in relevant:
                if device["start"] >= host["end"]:
                    break
                start, end = max(host["start"], device["start"]), min(host["end"], device["end"])
                if start >= end:
                    continue
                samples.append({"cpu_nvtx_row_id": host["row_id"], "gpu_kernel_row_id": device["row_id"],
                    "cpu_label": host["label"], "cpu_global_tid": host["globalTid"],
                    "kernel_global_pid": device["globalPid"], "device_id": device.get("deviceId"),
                    "stream_id": device.get("streamId"), "correlation_id": device.get("correlationId"),
                    "kernel_name_id": device.get("shortName", device.get("demangledName")),
                    "cpu_start_ns": host["start"], "cpu_end_ns": host["end"],
                    "kernel_start_ns": device["start"], "kernel_end_ns": device["end"],
                    "intersection_start_ns": start, "intersection_end_ns": end,
                    "intersection_ns": end - start})
                if len(samples) >= sample_limit:
                    break
            if len(samples) >= sample_limit:
                break
        result.update({"evidence_available": True, "overlap_measured": True, "overlap_observed": overlap_ns > 0,
            "reason": "Positive device-kernel intersection" if overlap_ns else "Device kernels are present but do not overlap CPU expert envelopes",
            "pid": cpu[0]["pid"], "serialized_global_pid": cpu[0]["globalPid"],
            "cpu_range_count": len(cpu), "device_kernel_count": len(relevant), "memcpy_rows_excluded": copies,
            "cpu_union_ns": cpu_ns, "gpu_compute_union_ns": gpu_ns, "intersection_union_ns": overlap_ns,
            "cpu_overlap_fraction": overlap_ns / cpu_ns if cpu_ns else 0,
            "gpu_compute_overlap_fraction": overlap_ns / gpu_ns if gpu_ns else 0,
            "cpu_union_seconds": cpu_ns / 1e9, "gpu_compute_union_seconds": gpu_ns / 1e9,
            "overlap_seconds": overlap_ns / 1e9, "gpu_device_ids": sorted({row.get("deviceId") for row in relevant if row.get("deviceId") is not None}),
            "samples": samples, "sample_limit": sample_limit})
    except (NoEvidence, sqlite3.Error) as error:
        result["reason"] = str(error)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/nsys-overlap.json"))
    parser.add_argument("--sample-limit", type=int, default=24)
    parser.add_argument("--pid", type=int)
    args = parser.parse_args(argv)
    if not args.sqlite.is_file():
        parser.error("Nsight SQLite export does not exist")
    if not 1 <= args.sample_limit <= 100:
        parser.error("sample-limit must be in 1..100")
    with sqlite3.connect(args.sqlite.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        result = analyze(connection, sample_limit=args.sample_limit, pid=args.pid)
    result["sqlite_path"] = str(args.sqlite.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(json.dumps({key: result.get(key) for key in ("evidence_available", "overlap_measured", "overlap_observed", "reason",
        "cpu_range_count", "device_kernel_count", "overlap_seconds", "cpu_overlap_fraction")}), flush=True)
    return 0 if result["evidence_available"] and result["overlap_observed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
