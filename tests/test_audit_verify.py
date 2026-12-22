"""Read a real T00 pair; mutate only temporary copies outside the checkout."""

import json
import runpy
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    ROOT, SUITE, EXE = map(Path, sys.argv[1:4])


@unittest.skipUnless(__name__ == "__main__", "requires explicit T00 pair, suite and executable")
class Audit(unittest.TestCase):
    def setUp(self):
        checker = HERE / "audit_verify.py"
        self.assertTrue(checker.exists(), "no independent T00 reader")
        self.check = runpy.run_path(str(checker))["audit"]

    def test_real_pair(self):
        result = self.check(ROOT, SUITE, EXE)
        self.assertEqual(len(result["runs"]), 2)
        self.assertEqual(result["bytes"], 10891912)

    def test_live_writer_and_revocation(self):
        for damage in ("busy", "missing", "revoked", "partial"):
            with self.subTest(damage=damage), tempfile.TemporaryDirectory() as temp:
                copy = Path(temp) / "pair"
                shutil.copytree(ROOT, copy)
                marker = copy / "t00-002/.writer"
                revoked = copy / "watch/t00-002.revoked.json"
                if damage == "busy":
                    import _winapi as win

                    handle = win.CreateFile(str(marker), 0x40000000, 0, 0, 3, 0, 0)
                    try:
                        with self.assertRaises((OSError, ValueError)):
                            self.check(copy, SUITE, EXE)
                    finally:
                        win.CloseHandle(handle)
                    self.assertEqual(self.check(copy, SUITE, EXE)["bytes"], 10891912)
                    continue
                if damage == "missing":
                    marker.unlink()
                elif damage == "partial":
                    revoked.with_suffix(".json.tmp").write_bytes(b"{")
                else:
                    revoked.write_bytes(b"{}")
                with self.assertRaises((OSError, ValueError)):
                    self.check(copy, SUITE, EXE)

    def test_wrong_monitor_binding(self):
        for field in ("binary", "suite", "stdout"):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as temp:
                copy = Path(temp) / "case"
                shutil.copytree(ROOT, copy)
                path = copy / "watch/t00-001.json"
                w = json.loads(path.read_bytes())
                w[field] = "0" * 64
                path.write_text(json.dumps(w))
                with self.assertRaises(ValueError):
                    self.check(copy, SUITE, EXE)

    def test_wrong_receipt_type(self):
        with tempfile.TemporaryDirectory() as temp:
            copy = Path(temp) / "case"
            shutil.copytree(ROOT, copy)
            p = copy / "watch/t00-002.stdout"
            data = json.loads(p.read_bytes())
            data["result"]["inner_exit"] = False
            p.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                self.check(copy, SUITE, EXE)

    def test_bad_watch(self):
        for k, v in [
            ("exit", None),
            ("exit", False),
            ("exit", 2),
            ("timed_out", True),
            ("pid", 1),
            ("elapsed_ms", 130001),
            ("elapsed_ms", 130000),
            ("exit_confirmed", False),
            ("kill_requested", True),
            ("deadline_ms", 130001),
            ("outcome", "TIMEOUT"),
            ("streams_closed", False),
        ]:
            with self.subTest(field=k, value=v), tempfile.TemporaryDirectory() as temp:
                copy = Path(temp) / "case"
                shutil.copytree(ROOT, copy)
                p = copy / "watch/t00-002.json"
                data = json.loads(p.read_bytes())
                data[k] = v
                p.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    self.check(copy, SUITE, EXE)

    def test_incomplete_or_corrupt(self):
        for name in [
            "batch.complete.json",
            "run.complete.json",
            "result.json",
            "inventory.csv",
            "events.jsonl",
            "manifest.json",
            "diff.json",
            "t00-002.json",
        ]:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temp:
                copy = Path(temp) / "case"
                shutil.copytree(ROOT, copy)
                p = next(copy.rglob(name))
                if name == "t00-002.json":
                    p.unlink()
                else:
                    p.write_bytes(p.read_bytes() + b" ")
                with self.assertRaises((ValueError, OSError)):
                    self.check(copy, SUITE, EXE)


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
