"""Quota and crash-safe publication for one Tiny Z06 candidate run."""

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path


def budget(mode):
    last, tickets, count, samples = {"long": (4223, 135, 139, 9), "short": (39, 78, 78, 39)}[mode]

    def state(m):
        return 238728 + 589824 * ((m + 255) // 256)

    ends = [*range(512, 4097, 512), *range(4097, 4224)]
    full = 2 * sum(map(state, ends)) if mode == "long" else 2 * 78 * state(39)
    pair = 2 * (state(last) + 248320 * 4)
    size = pair // 2 + 256 * 1024
    return {
        "tickets": tickets,
        "full_pair_bytes": full,
        "sample_pair_bytes": pair,
        "retained_bytes": samples * pair,
        "archive_bytes": size,
        "event_bytes": count * 4096,
        "terminal_bytes": 256 * 1024,
        "disk_bytes": (2 * samples + 1) * size + count * 4096 + 256 * 1024,
        "workspace_bytes": 14 * size + 32 * 1024 * 1024,
    }


def admit(plan, workspace, quota, free):
    if any(type(n) is not int or not 0 <= n < 2**64 for n in (workspace, quota, free)):
        raise ValueError("invalid byte limit")
    if workspace < plan["workspace_bytes"]:
        raise ValueError("BUDGET/POOL_LIMIT: comparison buffers")
    if min(quota, free) < plan["disk_bytes"]:
        raise ValueError("EVIDENCE/INCOMPLETE: disk admission")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def incomplete(why):
    return ValueError("EVIDENCE/INCOMPLETE: " + why)


class Writer:
    """One fresh directory. No PASS exists until all constituent files were verified."""

    def __init__(self, out, mode, *, workspace=1 << 30, quota=2 << 30, write=None):
        root = Path(__file__).resolve().parents[2]
        self.out = out.resolve()
        if (
            not out.is_absolute()
            or self.out.is_relative_to(root)
            or self.out.is_relative_to((root / "models").resolve())
        ):
            raise ValueError("require an external absolute run directory")
        self.mode = mode
        self.positions = set()
        self.plan = budget(mode)
        self.free = shutil.disk_usage(self.out.parent).free
        admit(self.plan, workspace, quota, self.free)
        self.out.mkdir()
        self.workspace, self.quota = workspace, quota
        self.write = write or (lambda f, buf: f.write(buf))
        self.used = self.peak_file = self.events = self.pairs = 0
        self.max_pairs = 39 if mode == "short" else 9
        self.files = {}
        self.closed = False

    def publish(self, name, buf, limit, terminal=False):
        if (
            self.closed
            or name in self.files
            or not name.isascii()
            or Path(name).name != name
            or not 0 < len(buf) <= limit
        ):
            raise incomplete("duplicate, unsafe or oversized artifact")
        size = len(buf)
        reserve = 0 if terminal else self.plan["terminal_bytes"]
        if (
            self.used + size + reserve > min(self.quota, self.plan["disk_bytes"])
            or shutil.disk_usage(self.out).free < size + reserve
        ):
            raise incomplete("insufficient remaining bytes")
        expected = digest(buf)
        dst = self.out / name
        # Unique, private temporary. A hard link creates the final name without replacement.
        try:
            fd, temp = tempfile.mkstemp(dir=self.out)
            try:
                with os.fdopen(fd, "wb") as f:
                    if self.write(f, buf) != size:
                        raise OSError("partial write")
                    f.flush()
                    os.fsync(f.fileno())
                if Path(temp).stat().st_size != size or digest(Path(temp).read_bytes()) != expected:
                    raise OSError("verification failed")
                os.link(temp, dst)
            finally:
                Path(temp).unlink(missing_ok=True)
        except OSError as exc:
            self.closed = True
            raise incomplete(f"{name}: {exc}") from exc
        self.files[name] = {"bytes": size, "sha256": expected}
        self.used += size
        self.peak_file = max(self.peak_file, size)

    def sample(self, kind, n, baseline, candidate):
        if self.pairs >= self.max_pairs or kind not in ("short", "probe", "main") or not 1 <= n <= 4223:
            raise incomplete("sample count or position")
        for side, data in [("b", baseline), ("rust", candidate)]:
            self.publish(f"{kind}-{n}-{side}.npz", data, self.plan["archive_bytes"])
        self.positions.add((kind, n))
        self.pairs += 1

    def event(self, record):
        if self.events * 4096 >= self.plan["event_bytes"]:
            raise incomplete("event capacity")
        self.publish(f"event-{self.events:03}.json", encode(record), 4096)
        self.events += 1

    def finish(self, info):
        passed = info["status"] == "PASS"
        expected = self.plan["event_bytes"] // 4096
        if passed:
            required = (
                {("short", n) for n in range(1, 40)}
                if self.mode == "short"
                else {
                    ("probe", 256),
                    ("probe", 257),
                    ("probe", 2051),
                    ("probe", 2052),
                    ("main", 4096),
                    ("main", 4223),
                }
            )
            if (
                self.positions != required
                or info.get("samples") != sorted(n for _, n in required)
                or info.get("injected")
                or info.get("first") is not None
            ):
                raise incomplete("wrong sample positions or injected pass")
        if (
            info["status"] not in ("PASS", "FAIL")
            or self.events != info["accepted"] + int(not passed)
            or (passed and self.events != expected)
        ):
            raise incomplete("missing terminal receipts or samples")
        if set(self.files) != {f.name for f in self.out.iterdir()}:
            raise incomplete("unexpected or missing file")
        for name, desc in self.files.items():
            path = self.out / name
            if (
                path.is_symlink()
                or path.stat().st_size != desc["bytes"]
                or digest(path.read_bytes()) != desc["sha256"]
            ):
                raise incomplete("changed evidence: " + name)
        report = dict(
            info,
            events=self.events,
            pairs=self.pairs,
            budget=self.plan,
            artifacts=dict(self.files),
            data_bytes=self.used,
            peak_data_file=self.peak_file,
            limits={"workspace": self.workspace, "quota": self.quota, "free_at_start": self.free},
        )
        self.publish("report.json", encode(report), self.plan["terminal_bytes"], terminal=True)
        self.closed = True
        return report
