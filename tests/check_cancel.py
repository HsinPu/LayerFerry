"""K04: target one new Windows console group; never broadcast to the caller."""

import _winapi as win
import argparse
import ctypes
import json
import runpy
import signal
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
A = runpy.run_path(str(HERE / "audit_verify.py"))
require, read, digest, parse = (A[k] for k in ("require", "read", "digest", "parse"))


def validate(result, exit_code):
    require(
        exit_code == 3
        and result["outer_exit"] == 3
        and result["inner_exit"] == 130
        and result["status"] == "BLOCKED",
        "wrong exit",
    )
    require(result["model_id"] is None and result["inventory"] is None, "published cancelled result")
    error = result["error"]
    require(
        isinstance(error, dict)
        and error.get("category") == "CANCELLED"
        and error.get("code") == "USER_CANCELLED"
        and error.get("outer_exit") == 3,
        "not a cooperative cancellation",
    )
    counts = result["cleanup"]
    require(
        set(counts) == {"source_leases", "input_handles", "pending_reads", "pending_cancels"}
        and all(type(n) is int and n == 0 for n in counts.values()),
        "incomplete cleanup",
    )


def exclusive(path):
    # OPEN_EXISTING with GENERIC_READ, no write access and no sharing.
    try:
        handle = win.CreateFile(str(path), 0x80000000, 0, 0, 3, 0, 0)
    except OSError as exc:
        if exc.winerror == 32:
            return False
        raise
    win.CloseHandle(handle)
    return True


def check_seals(folder, receipt, binary, source):
    sid = A["identity"](binary)
    run = receipt["run_id"]
    batch = receipt["batch_id"]
    keys = {"suite_id": sid, "case_id": "tiny-verify", "variant_id": "source", "batch_id": batch}
    require(
        all(receipt[k] == v for k, v in keys.items())
        and run.startswith("r-")
        and batch == "b" + run[1:]
        and all(x in "0123456789abcdef-" for x in run[2:]),
        "wrong batch identity",
    )
    variant = folder / sid / "tiny-verify" / "source"
    base = variant / run
    batch_raw = read(variant / "batches" / batch / "batch.complete.json")
    seal_raw = read(base / "run.complete.json")
    require(
        digest(batch_raw) == receipt["batch_sha256"]
        and parse(batch_raw)
        == {
            **keys,
            "status": "BLOCKED",
            "attempt": 1,
            "upstream": [],
            "runs": [{"run_id": run, "sha256": digest(seal_raw)}],
        },
        "wrong batch seal",
    )
    files = {k: read(base / k) for k in A["FILES"] if k != "inventory.csv"}
    items = [{"name": k, "bytes": len(raw), "sha256": digest(raw)} for k, raw in files.items()]
    require(
        not (base / "inventory.csv").exists()
        and parse(seal_raw) == {**keys, "run_id": run, "status": "BLOCKED", "files": items},
        "wrong run seal",
    )
    m = parse(files["manifest.json"])
    result = parse(files["result.json"])
    require(
        m["executable_sha256"] == binary
        and m["source_suite_sha256"] == source
        and m["run_id"] == run
        and all(m[k] == v for k, v in keys.items()),
        "manifest mismatch",
    )
    require(
        result == receipt["result"]
        and parse(files["diff.json"])["first_difference"] == result["error"],
        "result mismatch",
    )
    events = [parse(line) for line in files["events.jsonl"].splitlines()]
    require(
        [e["event"] for e in events] == ["verify_start", "verify_end", "source_cleanup"]
        and events[0]["run_id"] == run
        and events[1]["status"] == "BLOCKED"
        and events[2]["counts"] == result["cleanup"],
        "incomplete events",
    )
    validate(result, 3)


def execute(exe, suite, out):
    require(
        all(p.is_absolute() for p in (exe, suite, out))
        and not out.resolve().is_relative_to(PROJECT)
        and not out.exists(),
        "fresh absolute external destination required",
    )
    require(ctypes.windll.kernel32.GetConsoleCP() != 0, "run from a Windows console")
    model = PROJECT / "models/Tiny-Qwen4"
    inventory = PROJECT / "docs/tiny-qwen4-tensors.csv"
    source = read(suite)
    spec = parse(source)
    require(
        Path(spec["model_dir"]).resolve() == model.resolve()
        and Path(spec["inventory"]).resolve() == inventory.resolve(),
        "use pinned absolute directory suite",
    )
    binary = digest(read(exe))
    paths = [
        suite,
        inventory,
        model / "config.json",
        model / "generation_config.json",
        model / "model.safetensors",
    ]
    require(all(exclusive(p) for p in paths), "source already busy")
    out.mkdir()
    folder = out / "interrupted"
    marker = folder / ".writer"
    started = time.monotonic()
    command = [
        str(exe),
        "test",
        "tiny",
        "verify",
        "--suite",
        str(suite),
        "--out",
        str(folder),
        "--project-root",
        str(PROJECT),
    ]
    with subprocess.Popen(
        command,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as child:
        try:
            while not marker.exists():
                require(child.poll() is None and time.monotonic() - started < 10, "missed writer")
                time.sleep(0.001)
            # Avoid probing a file while the child is still opening the three leases.
            time.sleep(0.012)
            require(
                child.poll() is None
                and child.pid > 0
                and not exclusive(marker)
                and not exclusive(paths[-1]),
                "no live weight lease",
            )
            child.send_signal(signal.CTRL_BREAK_EVENT)
            sent = time.monotonic()
            stdout, stderr = child.communicate(timeout=10)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)
    elapsed = time.monotonic() - sent
    for name, raw in [("stdout", stdout), ("stderr", stderr)]:
        with (out / name).open("xb") as f:
            f.write(raw)
    receipt = parse(stdout)
    require(not stderr and receipt["run_id"].endswith("-" + format(child.pid, "x")), "bad child result")
    validate(receipt["result"], child.returncode)
    check_seals(folder, receipt, binary, digest(source))
    require(all(exclusive(p) for p in [*paths, marker]), "lease still held")
    retry = out / "retry"
    command[command.index(str(folder))] = str(retry)
    fresh = subprocess.run(command, capture_output=True, timeout=130, check=True)
    clean = parse(fresh.stdout)
    require(
        not fresh.stderr
        and clean["result"]["status"] == "PASS"
        and clean["result"]["model_id"] == A["MODEL"]
        and clean["suite_id"] == receipt["suite_id"]
        and clean["batch_id"] != receipt["batch_id"],
        "bad recovery",
    )
    require(digest(read(exe)) == binary and read(suite) == source, "inputs changed")
    with (out / "retry.stdout").open("xb") as f:
        f.write(fresh.stdout)
    report = {
        "status": "PASS",
        "exe": binary,
        "signal": "CTRL_BREAK_EVENT",
        "pid": child.pid,
        "outer": child.returncode,
        "inner": receipt["result"]["inner_exit"],
        "cleanup": receipt["result"]["cleanup"],
        "after_signal_ms": round(elapsed * 1000, 3),
        "batch": receipt["batch_sha256"],
        "retry": clean["batch_sha256"],
        "released": len(paths) + 1,
    }
    with (out / "report.json").open("x") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ["exe", "suite", "out"]:
        p.add_argument(name, type=Path)
    args = p.parse_args()
    execute(args.exe, args.suite, args.out)
