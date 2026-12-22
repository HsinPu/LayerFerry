"""Z06: bounded FP32 B comparison. Do not advance Rust until evidence is durable."""

import argparse
import io
import json
import math
import os
import runpy
import subprocess
import threading
import zipfile
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R = runpy.run_path(str(HERE / "retention_ref.py"))
W = runpy.run_path(str(HERE / "retention.py"))
C = runpy.run_path(str(HERE / "check_quant_long.py"))
TARGET = "runtime::executor::diagnostics::retention::z06_stream"
STATE_KEYS = tuple(R["shapes"](1))
FLOATS = tuple(k for k in STATE_KEYS if k not in R["INTEGERS"])


def read_bounded(path, cap):
    with path.open("rb") as f:
        data = f.read(cap + 1)
    if len(data) > cap:
        raise W["incomplete"]("oversized reference")
    return data


def reference(folder, expected):
    raw = read_bounded(folder / "reference.json", 256 << 10)
    if W["digest"](raw) != expected:
        raise W["incomplete"]("changed manifest")
    meta = json.loads(raw)
    mode = meta["case"]
    if (
        meta["scripts"] != {s: R["sha"](HERE / s) for s in ("generate.py", "retention_ref.py")}
        or meta["files"]
        != {
            s: R["sha"](R["MODEL"] / s)
            for s in ("config.json", "generation_config.json", "model.safetensors")
        }
        or meta["modeling"] != "9ff17dd92320b081b148e2352faa71d75ced1ae7f091bd5929bbba84869bc947"
        or meta["input_ids"] != R["fixed"](40 if mode == "short" else 4224)
        or meta["selector"] not in ("native", "stable-index-v1")
        or meta["cpu_threads"] != 1
        or meta["chunk"] != (1 if mode == "short" else 512)
        or meta["state_schema"] != "logical-v1"
        or meta["package_cap"]
        != (256 << 10) + sum(R["segment_limit"](kind) for kind, _ in R["points"](mode))
        or [(r["kind"], r["n"]) for r in meta["rows"]] != R["points"](mode)
    ):
        raise W["incomplete"]("reference source or plan")
    cursor = 0
    for item in meta["rows"]:
        if item["start"] != (cursor if item["kind"] == "main" else 0):
            raise W["incomplete"]("source segment order")
        if item["kind"] == "main":
            cursor = item["n"]
    return meta


def segment(folder, item, previous=None):
    path = folder / f"{item['kind']}-{item['n']}.npz"
    cap = R["segment_limit"](item["kind"])
    raw = read_bounded(path, cap)
    if W["digest"](raw) != item["sha256"]:
        raise W["incomplete"]("reference changed: " + path.name)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        files = z.infolist()
        if (
            sorted(x.filename for x in files) != sorted(k + ".npy" for k in (*C["FIELDS"], *STATE_KEYS))
            or any(x.compress_type != zipfile.ZIP_STORED for x in files)
            or sum(x.file_size for x in files) > cap
        ):
            raise W["incomplete"]("archive layout")
    with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
        target = {key: arrays[key] for key in arrays.files}
    if (
        target["logits"].shape != (248320,)
        or target["logits"].dtype != np.float32
        or int(target["logits"].argmax()) != item["argmax"]
    ):
        raise W["incomplete"]("reference shape or prediction")
    try:
        return R["restore"](target, previous, item["n"], item["start"], item["state_sha256"])
    except ValueError as exc:
        raise W["incomplete"](str(exc)) from exc


def marker(stream, tag):
    # libtest may prefix a line with the test name. No unbounded line or tensor reads.
    for _ in range(8):
        line = stream.readline(256 << 10)
        if not line or not line.endswith(b"\n"):
            break
        if tag in line:
            return json.loads(line.split(tag, 1)[1])
    raise W["incomplete"]("missing frame: " + tag.decode())


def receive(stream, index, kind, n):
    desc = marker(stream, b"LFZ06:")
    trace = desc["trace"]
    shapes = R["shapes"](n)
    size = 4 * (248320 + sum(math.prod(shapes[k]) for k in FLOATS))
    if (
        (desc["index"], desc["kind"], desc["n"], desc["bytes"]) != (index, kind, n, size)
        or trace["position"] + 1 != n
        or len(trace["layers"]) != 8
    ):
        raise W["incomplete"]("unexpected Rust packet")
    packet = stream.read(size)
    if len(packet) != size:
        raise W["incomplete"]("short Rust packet")
    data = np.frombuffer(packet, dtype="<f4")
    got = {
        "logits": data[:248320].copy(),
        "ple_recent": desc["ple_recent"],
        "qsa_positions": desc["qsa_positions"],
        "ple_rows": trace["ple_rows"],
        "hidden": trace["hidden"],
    }
    cursor = 248320
    for key in FLOATS:
        end = cursor + math.prod(shapes[key])
        got[key] = data[cursor:end].reshape(shapes[key])
        cursor = end
    if any(np.shape(got[k]) != shapes[k] for k in R["INTEGERS"]):
        raise W["incomplete"]("invalid integer metadata")
    for i, layer in enumerate(trace["layers"]):
        got.update({f"{i}_{key}": value for key, value in layer.items()})
    if got.keys() != set(C["FIELDS"]) | set(STATE_KEYS) or not np.isfinite(data).all():
        raise W["incomplete"]("invalid trace")
    return {
        k: np.asarray(
            v, dtype="<i8" if k.endswith(("_rows", "_experts")) or k in R["INTEGERS"] else "<f4"
        )
        for k, v in got.items()
    }


def compare(got, target, stats):
    # Compare every logical row, including old KV, in bounded slabs. Zero-length tails are valid.
    result = C["compare_fields"](
        {k: got[k] for k in C["FIELDS"]}, {k: target[k] for k in C["FIELDS"]}, stats
    )
    peaks = {}
    for key in STATE_KEYS:
        x, ref = got[key], target[key]
        integer = key in R["INTEGERS"]
        if x.shape != ref.shape or x.dtype != ref.dtype or x.dtype != ("<i8" if integer else "<f4"):
            raise ValueError(f"invalid state layout: {key}")
        if not np.isfinite(x).all() or not np.isfinite(ref).all():
            raise ValueError(f"nonfinite {key}")
        x = x.reshape(-1)
        ref = ref.reshape(-1)
        peaks[key] = 0.0
        for offset in range(0, len(x), 65536):
            a, b = x[offset : offset + 65536], ref[offset : offset + 65536]
            delta = np.abs(a - b)
            peaks[key] = max(peaks[key], float(delta.max()))
            bad = np.flatnonzero(a != b if integer else delta > 1e-5 + 1e-5 * np.abs(b))
            if len(bad):
                result["errors"] += len(bad)
                if result["first"] is None:
                    j = int(bad[0])
                    result["first"] = {
                        "field": key,
                        "index": offset + j,
                        "actual": a[j].item(),
                        "expected": b[j].item(),
                    }
    result["max_abs_state"] = max(peaks[k] for k in FLOATS)
    result["state_errors"] = peaks
    pred, expected = int(got["logits"].argmax()), int(target["logits"].argmax())
    if pred != expected:
        result["errors"] += 1
        if result["first"] is None:
            result["first"] = {"field": "argmax", "actual": pred, "expected": expected}
    result.update(argmax=pred, expected_id=expected)
    return result


def archive(got):
    with io.BytesIO() as buf:
        np.savez(buf, **got)
        return buf.getvalue()


def exchange(proc, writer, folder, meta, inject):
    stream, control = proc.stdout, proc.stdin
    assert stream is not None and control is not None
    if marker(stream, b"LFPLAN:") != writer.plan:
        raise W["incomplete"]("Rust/host budget mismatch")
    control.write(f"{writer.workspace} {writer.quota} {writer.free}\n".encode())
    control.flush()
    short = meta["case"] == "short"
    schedule = [(item["kind"], item) for item in meta["rows"]]
    if short:
        schedule.extend(("repeat", item) for item in meta["rows"])
    recent = deque(maxlen=2)
    saved, stats = {}, {}
    previous = None
    first, cursor, accepted = None, 0, 0
    peak, peak_state = 0.0, 0.0
    for index, (kind, item) in enumerate(schedule):
        n = item["n"]
        if kind in ("repeat", "probe") or (kind == "main" and n == 512):
            cursor = 0
            recent.clear()
        target = segment(folder, item, previous)
        previous = {k: target[k] for k in R["APPEND"]} if kind == "main" else None
        baseline = archive(target)
        got = receive(stream, index, kind, n)
        if inject is not None:
            inject(kind, n, got["logits"])
        detail = compare(got, target, stats)
        candidate = archive(got)
        sha = W["digest"](candidate)
        if kind == "repeat" and saved[n] != sha:
            writer.publish(f"repeat-{n}-diff.npz", candidate, writer.plan["archive_bytes"])
            if not detail["errors"]:
                detail.update(errors=1, first={"field": "repeat_digest"})
        mismatch = bool(detail["errors"])
        if kind != "repeat" and (short or n in R["SAMPLES"] or mismatch):
            for k, m, ref, rust in [*(recent if mismatch else []), (kind, n, baseline, candidate)]:
                if m not in saved:
                    writer.sample(k, m, ref, rust)
                    saved[m] = W["digest"](rust)
        if mismatch:
            first = dict(kind=kind, n=n, **detail["first"])
        peak = max(peak, detail["max_abs_logits"])
        peak_state = max(peak_state, detail["max_abs_state"])
        writer.event(
            dict(
                index=index,
                kind=kind,
                n=n,
                start=cursor,
                segment=item["sha256"],
                baseline=W["digest"](baseline),
                expected_state=item["state_sha256"],
                actual_state=R["state_digest"](got, n),
                candidate=sha,
                decision="abort" if mismatch else "accept",
                **detail,
            )
        )
        control.write(b"STOP\n" if mismatch else f"OK {index}\n".encode())
        control.flush()
        if mismatch:
            break
        if not short:
            recent.append((kind, n, baseline, candidate))
        cursor = n
        accepted += 1
    done = marker(stream, b"LFDONE:")
    if done != {
        "accepted": accepted,
        "position": cursor,
        "aborted": first is not None,
        "model": C["MODEL_ID"],
        "layout": C["Q"]["FP32"],
    } or (first is None and accepted != len(schedule)):
        raise W["incomplete"]("cursor or commit mismatch")
    return dict(
        status="FAIL" if first else "PASS",
        first=first,
        samples=sorted(saved),
        max_abs_logits=peak,
        field_stats=stats,
        state_schema=meta["state_schema"],
        max_abs_state=peak_state,
        **done,
    )


def run(folder, out, *, expected, workspace=1 << 30, quota=2 << 30, inject=None, write=None):
    folder = folder.resolve(strict=True)
    if out.resolve().is_relative_to(folder):
        raise ValueError("reference and candidate must be separate")
    meta = reference(folder, expected)
    writer = W["Writer"](out, meta["case"], workspace=workspace, quota=quota, write=write)
    exe = C["binary"]()
    digest = R["sha"](exe)
    cmd = [str(exe), "--exact", "--ignored", TARGET, "--nocapture"]
    with subprocess.Popen(
        cmd,
        cwd=R["ROOT"],
        env=dict(os.environ, LF_Z06=meta["case"]),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as proc:
        timer = threading.Timer(480, proc.kill)
        timer.start()
        try:
            data = exchange(proc, writer, folder, meta, inject)
            if (
                proc.wait() != 0
                or R["sha"](exe) != digest
                or R["sha"](folder / "reference.json") != expected
            ):
                raise W["incomplete"]("process, reference or executable changed")
        finally:
            timer.cancel()
            if proc.poll() is None:
                proc.kill()
    return writer.finish(
        dict(
            data,
            case=meta["case"],
            selector=meta["selector"],
            reference=expected,
            test_exe=digest,
            injected=inject is not None,
            scripts={
                f: R["sha"](HERE / f)
                for f in ("check_retention.py", "retention.py", "check_quant_long.py")
            },
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--sha256", required=True, help="digest returned by retention_ref.py")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workspace", type=int, default=1 << 30)
    p.add_argument("--quota", type=int, default=2 << 30)
    args = p.parse_args()
    result = run(
        args.reference, args.out, expected=args.sha256, workspace=args.workspace, quota=args.quota
    )
    print(json.dumps({k: v for k, v in result.items() if k != "artifacts"}))
    if result["status"] != "PASS":
        raise SystemExit(1)
