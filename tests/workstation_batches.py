"""Fresh full attempts only; old results never supply a missing child."""

import hashlib
import json
import os
import stat
from pathlib import Path

SUMMARY_LIMIT = 16 << 20


def need(ok, message):
    if not ok:
        raise ValueError("batch: " + message)


def identity(root):
    need(
        root.is_absolute() and root.is_dir() and not root.is_symlink() and not root.is_junction(),
        "directory",
    )
    info = root.stat()
    need(info.st_ino != 0, "missing file ID")
    return {"path": str(root.resolve(strict=True)), "device": info.st_dev, "inode": info.st_ino}


def _open_summary(path, flags):
    if os.name != "nt":
        return os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK)

    import _winapi
    import msvcrt

    # Share read/write as for a normal Python read; do not follow a leaf reparse point.
    open_reparse_point = 0x00200000  # FILE_FLAG_OPEN_REPARSE_POINT
    handle = _winapi.CreateFile(
        path, _winapi.GENERIC_READ, 3, 0, _winapi.OPEN_EXISTING, open_reparse_point, 0
    )
    try:
        return msvcrt.open_osfhandle(handle, flags)
    except OSError:
        _winapi.CloseHandle(handle)
        raise


def _regular(info):
    return stat.S_ISREG(info.st_mode) and not (
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def read_summary(path):
    for parent in reversed(path.parents):
        need(not parent.is_symlink() and not parent.is_junction(), "seal")
    try:
        expected = path.lstat()
    except (FileNotFoundError, NotADirectoryError) as e:
        raise ValueError("batch: seal") from e
    need(_regular(expected), "seal")
    with open(path, "rb", opener=_open_summary) as f:
        opened = os.fstat(f.fileno())
        need(_regular(opened) and os.path.samestat(expected, opened), "seal")
        raw = f.read(SUMMARY_LIMIT + 1)
    need(len(raw) <= SUMMARY_LIMIT, "seal")
    return raw


def digest(path):
    return hashlib.sha256(read_summary(path)).hexdigest()


def sealed_summary(path, seal):
    raw = read_summary(path)
    need(hashlib.sha256(raw).hexdigest() == seal, "summary pin")

    def unique(pairs):
        item = dict(pairs)
        need(len(item) == len(pairs), "duplicate JSON key")
        return item

    report = json.loads(raw, object_pairs_hook=unique)
    need(type(report) is dict, "summary object")
    return report


def guard(root, report):
    need(report["directory"] == identity(root), "relocated or replaced directory")
    for name in ("batch.revoked.json.tmp", "batch.revoked.json"):
        try:
            (root / name).lstat()
        except FileNotFoundError:
            continue
        raise ValueError("revoked or pending revocation")


def entry(root, seal, report):
    guard(root, report)
    need(digest(root / "summary.json") == seal, "changed summary")
    return {k: report[k] for k in ("suite_id", "attempt", "directory", "status")} | {"seal": seal}


def history(entries, suite, check):
    need(type(entries) is list and len(entries) <= 16, "chain limit")
    valid = []
    seen = set()
    for i, item in enumerate(entries, 1):
        need(
            type(item["attempt"]) is int and item["attempt"] == i and item["suite_id"] == suite,
            "foreign attempt",
        )
        root = Path(item["directory"]["path"])
        need(root not in seen, "repeated path")
        seen.add(root)
        report = check(root, item["seal"])
        need(
            report["history"] == valid and entry(root, item["seal"], report) == item, "changed history"
        )
        valid.append(item)
    return valid


def recheck(entries):
    for item in entries:
        root = Path(item["directory"]["path"])
        guard(root, item)
        need(digest(root / "summary.json") == item["seal"], "changed parent")


def revoke(root, seal, plan, reason):
    need(reason in ("damaged", "invalid", "withdrawn"), "unknown reason")
    path = root / "summary.json"
    report = sealed_summary(path, seal)
    need(
        report["suite_id"] == plan["suite_id"] and report["exe"] == plan["exe_sha256"],
        "foreign revocation",
    )
    payload = json.dumps({"seal": seal, "suite_id": report["suite_id"], "reason": reason}).encode()
    need(digest(path) == seal, "changed summary")
    guard(root, report)
    marker = root / "batch.revoked.json.tmp"
    with marker.open("xb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    need(
        digest(path) == seal and identity(root) == report["directory"],
        "changed during revoke",
    )
    os.link(marker, root / "batch.revoked.json")
    marker.unlink()
