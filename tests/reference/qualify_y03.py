"""Qualify a sealed logical-v1 B package against the independent no-cache A path."""

import argparse
import io
import runpy
from contextlib import closing
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
Y = runpy.run_path(str(HERE / "y03_oracle.py"))
Z, R = Y["Z"], Y["R"]
W = Z["W"]
SAMPLES = R["SAMPLES"]
SCRIPTS = (
    "qualify_y03.py",
    "y03_oracle.py",
    "check_retention.py",
    "check_quant_long.py",
    "retention.py",
    "retention_ref.py",
    "generate.py",
)


def schedule(mode):
    if mode == "short":
        return [(n - 1, n, (n,)) for n in range(1, 40)]
    if mode not in ("long", "cut"):
        raise ValueError("invalid Y03 case")
    ends = {n for k, n in R["points"]("long") if k == "main" or mode == "cut"}
    start, tickets = 0, []
    for end in sorted(ends):
        points = tuple(n for n in SAMPLES if start < n < end) + (end,)
        tickets.append((start, end, points))
        start = end
    return tickets


def prefixes(mode):
    return tuple(range(1, 40)) if mode == "short" else SAMPLES


def coverage(mode):
    events = []
    for n in prefixes(mode):
        if mode == "short":
            events.append(("repeat", n, 0, n))
        if n in R["PROBES"] or mode == "short":
            events.append(("sealed", n, 0, n))
    for start, end, points in schedule(mode):
        events.append(("rebuild", end, start, end))
        for n in points:
            if n in prefixes(mode):
                events.append(("original", n, start, end))
    if mode == "long":
        events.extend(("cut", end, start, end) for start, end, _ in schedule("cut"))
    return events


def eligible(mode, events):
    return [(e["kind"], e["n"], e["start"], e["end"]) for e in events] == coverage(mode) and all(
        e["errors"] == 0 and e["first"] is None for e in events
    )


def scripts():
    return {name: R["sha"](HERE / name) for name in SCRIPTS}


def read_tensor(path, digest, cap):
    data = Z["read_bounded"](path, cap)
    if W["digest"](data) != digest:
        raise W["incomplete"]("changed Y03 observation")
    with np.load(io.BytesIO(data), allow_pickle=False) as f:
        return {name: f[name] for name in f.files}


class Audit:
    def __init__(self, folder, expected, out):
        self.folder = folder.resolve(strict=True)
        if out.resolve().is_relative_to(self.folder):
            raise ValueError("separate evidence from the reference")
        self.expected = expected
        self.meta = Z["reference"](self.folder, expected)
        self.mode = self.meta["case"]
        self.frozen = scripts()
        self.items = {item["n"]: item for item in self.meta["rows"]}
        self.writer = W["Writer"](out, self.mode)
        self.events, self.stats = [], {}
        self.peaks = {}

    def store(self, name, row):
        self.writer.publish(name, Z["archive"](row), self.writer.plan["archive_bytes"])

    def cold(self, n):
        name = f"a-{n}.npz"
        return read_tensor(
            self.writer.out / name, self.writer.files[name]["sha256"], self.writer.plan["archive_bytes"]
        )

    def record(self, kind, start, end, n, actual, expected, *, state=True):
        detail = Y["compare"](actual, expected, n, state=state, stats=self.stats)
        for key, peak in detail.pop("state_errors", {}).items():
            self.peaks[key] = max(self.peaks.get(key, 0.0), peak)
        # Samples have a complete A state; interior rows use their original ticket's logits only.
        keys = (*Y["FIELDS"], *Z["STATE_KEYS"]) if state else Y["FIELDS"]
        actual_sha = W["digest"](Z["archive"]({k: actual[k] for k in keys}))
        expected_sha = W["digest"](Z["archive"]({k: expected[k] for k in keys}))
        if kind == "repeat" and actual_sha != expected_sha:
            detail["errors"] += 1
            detail["first"] = detail["first"] or {"field": "cold_repeat_digest"}
        if state:
            detail["state_sha256"] = R["state_digest"](actual, n)
            if kind == "rebuild" and detail["state_sha256"] != self.items[n]["state_sha256"]:
                detail["errors"] += 1
                detail["first"] = detail["first"] or {"field": "rebuilt_state_digest"}
        self.events.append(
            dict(
                kind=kind,
                n=n,
                start=start,
                end=end,
                local_index=n - start - 1,
                observed=actual_sha,
                baseline=expected_sha,
                **detail,
            )
        )
        if detail["errors"]:
            self.store("first-difference.npz", actual)
            return False
        return True

    def run(self, engine):
        for field, value in (
            ("torch", engine.t.__version__),
            ("transformers", engine.g["transformers"].__version__),
            ("numpy", np.__version__),
            ("files", engine.g["EXPECTED"]),
            ("cpu_threads", engine.t.get_num_threads()),
        ):
            if self.meta[field] != value:
                raise ValueError("incompatible reference: " + field)
        samples = prefixes(self.mode)
        # Generate A from scratch before opening any cached answers. Cold short prefixes repeat bitwise.
        for n in samples:
            fresh = engine.cold(n)
            self.store(f"a-{n}.npz", fresh)
            if self.mode == "short" and not self.record("repeat", 0, n, n, engine.cold(n), fresh):
                return
            if self.mode == "short" or n in R["PROBES"]:
                source = Z["segment"](self.folder, self.items[n])
                if not self.record("sealed", 0, n, n, source, fresh):
                    return
            if self.mode == "long":
                print("A", n, int(fresh["logits"].argmax()), flush=True)
        for group in ["short"] if self.mode == "short" else ["long", "cut"]:
            cache = previous = None
            for start, end, points in schedule(group):
                rows, cache = engine.step(start, end, cache, points)
                last = dict(rows[end], **R["state"](cache, end))
                item = self.items[end]
                if group == "cut" and end in samples:
                    ref = self.cold(end)
                else:
                    ref = Z["segment"](self.folder, item, previous)
                # Only main ends advance the source delta chain. Never use an observed state to rebuild B.
                if item["kind"] == "main":
                    if group == "cut" and end in samples:
                        base = Z["segment"](self.folder, item, previous)
                    else:
                        base = ref
                    previous = {k: base[k] for k in R["APPEND"]}
                if group == "cut":
                    if not self.record("cut", start, end, end, last, ref):
                        return
                    if end in samples:
                        self.store(f"cut-{end}.npz", last)
                    continue
                if not self.record("rebuild", start, end, end, last, ref):
                    return
                for n in points:
                    if n not in samples:
                        continue
                    actual = last if n == end else rows[n]
                    if not self.record("original", start, end, n, actual, self.cold(n), state=n == end):
                        return
                    if group == "long":
                        self.store(f"original-{n}.npz", rows[n])
                        print("original", start, end, n, n - start - 1, flush=True)

    def finish(self, faults):
        ok = eligible(self.mode, self.events)
        if not ok and (not self.events or not self.events[-1]["errors"]):
            raise W["incomplete"]("missing comparisons")
        if self.frozen != scripts() or Z["reference"](self.folder, self.expected) != self.meta:
            raise W["incomplete"]("changed qualification sources")
        self.writer.publish("events.json", W["encode"](self.events), 512 << 10)
        for name, spec in self.writer.files.items():
            if R["sha"](self.writer.out / name) != spec["sha256"]:
                raise W["incomplete"]("changed Y03 evidence")
        proof = {
            "schema": "y03-v1",
            "case": self.mode,
            "selector": self.meta["selector"],
            "reference": self.expected,
            "scripts": self.frozen,
            "status": "PASS" if ok else "FAIL",
            "events": len(self.events),
            "first": None if ok else self.events[-1],
            "samples": list(prefixes(self.mode)),
            "faults": faults,
            "field_stats": self.stats,
            "state_peaks": self.peaks,
            "artifacts": dict(self.writer.files),
        }
        self.writer.publish(
            "qualification.json", W["encode"](proof), self.writer.plan["terminal_bytes"], terminal=True
        )
        return proof


def qualify(folder, expected, out):
    audit = Audit(folder, expected, out)
    with closing(Y["Observer"](stable=audit.meta["selector"] == "stable-index-v1")) as engine:
        faults = engine.faults()
        audit.run(engine)
    return audit.finish(faults)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = qualify(args.reference, args.sha256, args.out)
    print(
        report["case"],
        report["selector"],
        report["status"],
        report["events"],
        report["first"],
        R["sha"](args.out / "qualification.json"),
    )
    raise SystemExit(int(report["status"] != "PASS"))
