"""Y03: require upstream A/B qualification before comparing original and split Rust tickets."""

import argparse
import json
import os
import runpy
import subprocess
import threading
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
Q = runpy.run_path(str(HERE / "qualify_y03.py"))
R, Z, Y, W = (Q[k] for k in ("R", "Z", "Y", "W"))
TARGET = "runtime::executor::diagnostics::retention::y03::y03_stream"


def cases(mode):
    if mode == "long":
        return [
            (kind, start, end, points)
            for kind, plan in (("main", "long"), ("cut", "cut"))
            for start, end, points in Q["schedule"](plan)
        ]
    if mode != "short":
        raise ValueError("unknown Y03 mode")
    tickets = []
    for chunk in (1, 4, 8, 32):
        start = 0
        for end in (*range(chunk, 33, chunk), *range(33, 40)):
            tickets.append((f"c{chunk}", start, end, tuple(range(start + 1, end + 1))))
            start = end
    return tickets


def gate(proof, events):
    mode = proof["case"]
    faults = proof["faults"]
    if (
        mode not in ("short", "long")
        or proof["schema"] != "y03-v1"
        or proof["status"] != "PASS"
        or proof["scripts"] != Q["scripts"]()
        or proof["first"] is not None
        or proof["events"] != len(events)
        or proof["samples"] != list(Q["prefixes"](mode))
        or not Q["eligible"](mode, events)
        or set(faults) != set(Y["FAULTS"])
        or any(
            f["last_good"] != 3 or f["n"] != 4 or not f["first"] or f["errors"] <= 0
            for f in faults.values()
        )
        or any(
            e["local_index"] != e["n"] - e["start"] - 1
            or e["argmax"] != e["expected_id"]
            or (e["kind"] == "repeat" and e["observed"] != e["baseline"])
            for e in events
        )
    ):
        raise W["incomplete"]("invalid Y03 qualification")


def qualified(folder, proof_dir, expected):
    raw = Z["read_bounded"](proof_dir / "qualification.json", 256 << 10)
    if W["digest"](raw) != expected:
        raise W["incomplete"]("qualification digest")
    proof = json.loads(raw)
    data = Z["read_bounded"](proof_dir / "events.json", 512 << 10)
    events = json.loads(data)
    gate(proof, events)
    meta = Z["reference"](folder, proof["reference"])
    if (meta["case"], meta["selector"]) != (proof["case"], proof["selector"]):
        raise W["incomplete"]("wrong reference for qualification")
    names = {"events.json"}
    roles = ("a",) if meta["case"] == "short" else ("a", "cut", "original")
    names.update(f"{role}-{n}.npz" for n in proof["samples"] for role in roles)
    if (
        set(proof["artifacts"]) != names
        or W["digest"](data) != proof["artifacts"]["events.json"]["sha256"]
    ):
        raise W["incomplete"]("missing qualification evidence")
    cap = W["budget"](meta["case"])["archive_bytes"]
    for name in names:
        path = proof_dir / name
        item = proof["artifacts"][name]
        if (
            path.is_symlink()
            or not path.is_file()
            or not 0 < item["bytes"] <= cap
            or path.stat().st_size != item["bytes"]
            or R["sha"](path) != item["sha256"]
        ):
            raise W["incomplete"](f"qualification artifact: {name}")
    return meta, proof


def exchange(proc, folder, proof_dir, meta, proof, writer, inject):
    mode = meta["case"]
    items = {item["n"]: item for item in meta["rows"]}
    stream, control = proc.stdout, proc.stdin
    assert stream is not None and control is not None
    historical = deque(maxlen=2)
    tickets = cases(mode)
    expected_rows = sum(len(t[3]) for t in tickets)
    # Two 2 KiB row receipts use the same space as one 4 KiB Z06 event.
    if expected_rows * 2048 > writer.plan["event_bytes"]:
        raise W["incomplete"]("Y03 event budget")
    saved, fingerprints, stats, peaks = set(), {}, {}, {}
    index = commits = position = 0
    first = previous = None
    for kind, start, end, points in tickets:
        if not start:
            previous = None
            historical.clear()
            position = 0
        if position != start:
            raise W["incomplete"]("noncontiguous ticket")
        for n in points:
            item = items[n]
            ref = Z["segment"](folder, item, previous)
            if item["kind"] == "main":
                previous = {k: ref[k] for k in R["APPEND"]}
            got = Z["receive"](stream, index, kind, n)
            if inject is not None:
                inject(kind, n, got)
            diff = Y["compare"](got, ref, n, stats=stats)
            for key, peak in diff.pop("state_errors").items():
                peaks[key] = max(peaks.get(key, 0.0), peak)
            if n in proof["samples"]:
                name = f"a-{n}.npz"
                cold = Q["read_tensor"](
                    proof_dir / name, proof["artifacts"][name]["sha256"], writer.plan["archive_bytes"]
                )
                check = Y["compare"](got, cold, n)
                diff["cold"] = {
                    k: check[k] for k in ("max_abs_logits", "max_abs_state", "errors", "first")
                }
                if check["errors"] and not diff["errors"]:
                    diff.update(first=check["first"], errors=check["errors"])
                del cold
            raw = Z["archive"](got)
            fingerprint = W["digest"](raw)
            if fingerprints.setdefault(n, fingerprint) != fingerprint and not diff["errors"]:
                diff.update(first={"field": "schedule_identity"}, errors=1)
            if diff["errors"]:
                first = dict(kind=kind, n=n, start=start, end=end, **diff["first"])
                for pos, source, candidate in [*historical, (n, Z["archive"](ref), raw)]:
                    for side, artifact in (("b", source), ("rust", candidate)):
                        writer.publish(f"diff-{pos}-{side}.npz", artifact, writer.plan["archive_bytes"])
            elif n in proof["samples"] and n not in saved:
                writer.publish(f"sample-{n}.npz", raw, writer.plan["archive_bytes"])
                saved.add(n)
            event = dict(
                index=index,
                kind=kind,
                start=start,
                end=end,
                n=n,
                source=item["sha256"],
                candidate=fingerprint,
                actual_state=R["state_digest"](got, n),
                expected_state=item["state_sha256"],
                **diff,
            )
            writer.publish(f"event-{index:03}.json", W["encode"](event), 2048)
            control.write(b"STOP\n" if first else f"OK {index}\n".encode())
            control.flush()
            if first:
                break
            historical.append((n, Z["archive"](ref), raw))
            index += 1
        position = start if first else end
        receipt = Z["marker"](stream, b"LFSPAN:")
        if receipt != {
            "kind": kind,
            "start": start,
            "end": end,
            "position": position,
            "commit": first is None,
        }:
            raise W["incomplete"]("wrong commit boundary")
        if first:
            break
        commits += 1
    done = Z["marker"](stream, b"LFEND:")
    if done != {
        "model": Z["C"]["MODEL_ID"],
        "layout": Z["C"]["Q"]["FP32"],
        "position": position,
        "aborted": first is not None,
        "confirmed": index,
        "commits": commits,
    }:
        raise W["incomplete"]("unexpected Rust terminal state")
    if first is None and (
        inject is not None
        or sorted(saved) != proof["samples"]
        or commits != len(tickets)
        or index != expected_rows
        or len(fingerprints) != len(items)
    ):
        raise W["incomplete"]("invalid Y03 coverage")
    return dict(
        status="FAIL" if first else "PASS",
        case=mode,
        selector=meta["selector"],
        events=index + int(bool(first)),
        distinct_positions=len(fingerprints),
        samples=sorted(saved),
        first=first,
        field_stats=stats,
        state_peaks=peaks,
        **done,
    )


def run(folder, proof_dir, expected, out, *, inject=None, workstation=None):
    folder, proof_dir = folder.resolve(strict=True), proof_dir.resolve(strict=True)
    if any(out.resolve().is_relative_to(d) for d in (folder, proof_dir)):
        raise ValueError("separate the output from the references")
    meta, proof = qualified(folder, proof_dir, expected)
    writer = W["Writer"](out, meta["case"])
    if workstation is None:
        exe = Z["C"]["binary"]()
        args = [str(exe), "--exact", "--ignored", TARGET, "--nocapture"]
    else:
        if not workstation.is_absolute() or meta["case"] not in ("short", "long") or inject is not None:
            raise ValueError("fixed workstation observation only")
        exe = workstation.resolve(strict=True)
        args = [str(exe), "lab", "y03", meta["case"]]
    checksum = R["sha"](exe)
    checker = R["sha"](Path(__file__))
    with subprocess.Popen(
        args,
        cwd=R["ROOT"],
        env=dict(os.environ, LF_Y03=meta["case"], CUDA_VISIBLE_DEVICES="-1"),
        stdout=subprocess.PIPE,
        stdin=subprocess.PIPE,
    ) as proc:
        timer = threading.Timer(900, proc.kill)
        timer.start()
        try:
            if workstation is not None:
                proc.stdin.write(
                    b"LF-Y03-SHORT-V1\n" if meta["case"] == "short" else b"LF-Y03-LONG-V1\n"
                )
                proc.stdin.flush()
            result = exchange(proc, folder, proof_dir, meta, proof, writer, inject)
            if (
                proc.wait() != int(workstation is not None and result["aborted"])
                or R["sha"](exe) != checksum
                or R["sha"](Path(__file__)) != checker
            ):
                raise W["incomplete"]("process or program changed")
        finally:
            timer.cancel()
            if proc.poll() is None:
                proc.kill()
    qualified(folder, proof_dir, expected)
    if set(writer.files) != {f.name for f in writer.out.iterdir()}:
        raise W["incomplete"]("unexpected artifact")
    for name, desc in writer.files.items():
        path = writer.out / name
        if (
            path.is_symlink()
            or path.stat().st_size != desc["bytes"]
            or R["sha"](path) != desc["sha256"]
        ):
            raise W["incomplete"]("changed Y03 output")
    result.update(
        reference=proof["reference"],
        qualification=expected,
        test_exe=checksum,
        checker=checker,
        artifacts=dict(writer.files),
        data_bytes=writer.used,
        injected=inject is not None,
    )
    if workstation is not None:
        result["workstation_exe"] = result.pop("test_exe")
    writer.publish("report.json", W["encode"](result), writer.plan["terminal_bytes"], terminal=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--qualification", type=Path, required=True)
    p.add_argument("--sha256", required=True, help="SHA-256 printed by qualify_y03.py")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workstation", type=Path)
    args = p.parse_args()
    summary = run(
        args.reference, args.qualification, args.sha256, args.out, workstation=args.workstation
    )
    print({k: v for k, v in summary.items() if k not in ("artifacts", "field_stats")})
    raise SystemExit(int(summary["status"] != "PASS"))
