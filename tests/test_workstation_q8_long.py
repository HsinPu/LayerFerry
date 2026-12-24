"""Recheck Y11 long receipts and reject mixed streams on a disposable copy."""

import json
import runpy
import shutil
import sys
import tempfile
import unittest
from pathlib import Path


class Receipts(unittest.TestCase):
    def test_controls(self):
        if __name__ != "__main__" or len(sys.argv) != 4:
            self.skipTest("requires EXE BASE CAPTURE")
        exe, base, source = map(Path, sys.argv[1:])
        m = runpy.run_path(str(Path(__file__).with_name("workstation_suite.py")))
        plan = m["discover"](exe)
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "copy"
            shutil.copytree(source, folder)
            path = folder / "report.json"
            raw = path.read_bytes()

            def verify():
                return m["long_q8"](base, folder, plan)

            result = verify()
            self.assertEqual(result["control"]["rows"], 128)
            for key, value in [
                ("workstation_exe", "0" * 64),
                ("native.failed", [] if result["selectors"]["native"]["failed"] else ["prefix-256"]),
                ("native.rows.0.n", 257),
                ("stable-index-v1.rows.3.candidate", "0" * 64),
                ("summaries.force.tail", 0),
                ("summaries.greedy.generated", []),
                ("fp32_vs_q8_forced.route_sets", 0),
            ]:
                with self.subTest(key=key):
                    report = json.loads(raw)
                    row = report
                    parts = key.split(".")
                    for part in parts[:-1]:
                        row = row[int(part) if part.isdigit() else part]
                    row[parts[-1]] = value
                    path.write_text(json.dumps(report), encoding="utf8")
                    with self.assertRaises(ValueError):
                        verify()
            path.write_bytes(raw)
            (folder / "prefix-256.npz").unlink()
            with self.assertRaises(ValueError):
                verify()


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
