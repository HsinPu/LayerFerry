"""Contract tests for the bounded Tiny evidence writer."""

import errno
import runpy
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = runpy.run_path(str(HERE / "retention_ref.py"))


W = runpy.run_path(str(HERE / "retention.py"))


class Plan(unittest.TestCase):
    def test_points(self):
        long = R["points"]("long")
        self.assertEqual(len(long), 139)
        self.assertEqual(
            [n for k, n in long if k == "main"], [*range(512, 4097, 512), *range(4097, 4224)]
        )
        self.assertEqual([n for _, n in long if n in R["SAMPLES"]], list(R["SAMPLES"]))
        short = R["points"]("short")
        self.assertEqual(len(short), 39)
        self.assertEqual(len(set(short)), 39)
        self.assertEqual(R["fixed"](4224)[-1], 6297)


class Limits(unittest.TestCase):
    def setUp(self):
        self.plan = W["budget"]("long")

    def test_exact(self):
        p = self.plan
        self.assertEqual(p["retained_bytes"], 202662288)
        self.assertEqual(p["full_pair_bytes"], 2696251248)
        ws, cap = p["workspace_bytes"], p["disk_bytes"]
        self.assertGreaterEqual(ws, 7 * p["sample_pair_bytes"] + (32 << 20))
        W["admit"](p, ws, cap, cap)
        for args, code in [
            ((ws - 1, cap, cap), "BUDGET"),
            ((ws, cap - 1, cap), "EVIDENCE"),
            ((ws, cap, cap - 1), "EVIDENCE"),
        ]:
            with self.assertRaisesRegex(ValueError, code):
                W["admit"](p, *args)


class Publishing(unittest.TestCase):
    def test_interrupted_and_full(self):
        for fault in ("disk", "half"):
            with tempfile.TemporaryDirectory() as d:
                out = Path(d) / "failed"

                def fail(f, data, fault=fault):
                    if fault == "disk":
                        raise OSError(errno.ENOSPC, "injected full disk")
                    f.write(data[: len(data) // 2])
                    raise InterruptedError("injected interrupted write")

                obj = W["Writer"](out, "long", write=fail)
                with self.assertRaisesRegex(ValueError, "INCOMPLETE"):
                    obj.sample("main", 4096, b"B" * 64, b"R" * 64)
                self.assertFalse((out / "report.json").exists())
                self.assertEqual(list(out.iterdir()), [])
                with self.assertRaises(FileExistsError):
                    W["Writer"](out, "long")

    def test_no_truncation_or_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "a"
            obj = W["Writer"](out, "short")
            obj.sample("short", 1, b"B", b"R")
            self.assertEqual(obj.used, 2)
            with self.assertRaisesRegex(ValueError, "INCOMPLETE"):
                obj.sample("short", 1, b"X", b"Z")
            self.assertEqual((out / "short-1-b.npz").read_bytes(), b"B")
            self.assertFalse((out / "report.json").exists())
            with self.assertRaisesRegex(ValueError, "INCOMPLETE"):
                W["Writer"](Path(d) / "b", "short", quota=W["budget"]("short")["disk_bytes"] - 1)
            self.assertFalse((Path(d) / "b").exists())

    def test_terminal_requires_complete_records(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "record"
            obj = W["Writer"](out, "long")
            with self.assertRaisesRegex(ValueError, "INCOMPLETE"):
                obj.finish({"status": "PASS", "accepted": 139})
            self.assertFalse((out / "report.json").exists())
            other = W["Writer"](Path(d) / "malformed", "short")
            with self.assertRaisesRegex(ValueError, "INCOMPLETE"):
                other.event({"payload": "x" * 4096})

    def test_changed_sample_never_passes(self):
        with tempfile.TemporaryDirectory() as d:
            obj = W["Writer"](Path(d) / "sample", "long")
            obj.sample("main", 4096, b"B", b"R")
            obj.event({"n": 4096})
            (obj.out / "main-4096-rust.npz").write_bytes(b"X")
            with self.assertRaisesRegex(ValueError, "INCOMPLETE"):
                obj.finish({"status": "FAIL", "accepted": 0})
            self.assertFalse((obj.out / "report.json").exists())

    def test_wrong_positions_are_not_coverage(self):
        with tempfile.TemporaryDirectory() as d:
            obj = W["Writer"](Path(d) / "misplaced", "long")
            for n in range(1, 7):
                obj.sample("main", n, b"B", b"R")
            for n in range(139):
                obj.event({"index": n, "decision": "accept"})
            with self.assertRaisesRegex(ValueError, "INCOMPLETE"):
                obj.finish({"status": "PASS", "accepted": 139, "samples": list(range(1, 7))})
            self.assertFalse((obj.out / "report.json").exists())

    def test_mid_run_reserve_and_short_write(self):
        with tempfile.TemporaryDirectory() as d:
            for label in ("quota", "short"):
                out = Path(d) / label
                with self.subTest(label=label):
                    obj = W["Writer"](out, "long")
                    obj.event({"index": 0})
                    if label == "quota":
                        obj.quota = obj.used + obj.plan["terminal_bytes"]
                    else:
                        obj.write = lambda f, data: f.write(data[:3])
                    with self.assertRaisesRegex(ValueError, "INCOMPLETE"):
                        obj.event({"index": 1})
                    self.assertEqual([f.name for f in out.iterdir()], ["event-000.json"])


if __name__ == "__main__":
    unittest.main()
