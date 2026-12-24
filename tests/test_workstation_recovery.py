"""Tamper only isolated records; keep native and stable verdicts separate."""

import json
import runpy
import shutil
import sys
import tempfile
import unittest
from pathlib import Path


class Recovery(unittest.TestCase):
    def test_controls(self):
        if __name__ != "__main__" or len(sys.argv) != 2:
            self.skipTest("provide v42 job")
        job = Path(sys.argv[1])
        plan = json.loads((job / "plan.json").read_bytes())

        def verifier(name):
            return runpy.run_path(
                str(Path(__file__).parent / "reference" / ("workstation_" + name + ".py"))
            )["verify"]

        mapped = verifier("mapped")
        data = (job / "mapped-execution.log").read_bytes()
        self.assertEqual(len(mapped(data, plan)["first_gate"]), 48)
        for key in ("output", "gate"):
            raw = json.loads(data)
            events = raw["cases"][0]["records"]
            events[1][key] = events[0][key]
            with self.assertRaises(ValueError):
                mapped(json.dumps(raw), plan)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            shutil.copyfile(job / "z05.log", out / "z05.log")
            shutil.copytree(job / "retention-io", out / "retention-io")
            io = verifier("retention_io")
            io(out)
            for name in ["short", "interrupt", "quota", "enospc"]:
                path = out / "retention-io" / name / "dispatch.bin"
                path.write_bytes(b"partial")
                with self.assertRaises(ValueError):
                    io(out)
                path.unlink()
            io(out)
            tail = verifier("native_tail")
            root = out / "native-tail"
            shutil.copytree(job / "native-tail", root)
            path = root / "candidate.json"
            raw = path.read_bytes()
            baseline = tail(root, plan)
            self.assertEqual(baseline["selectors"]["stable"]["status"], "PASS")
            self.assertEqual(baseline["selectors"]["native"]["status"], "FAIL")
            r = json.loads(raw)
            r["events"][0]["cancel"] = "PASS"
            path.write_text(json.dumps(r))
            with self.assertRaises(ValueError):
                tail(root, plan)
            r = json.loads(raw)
            r["events"][0]["layers"][0]["selected"] = []
            path.write_text(json.dumps(r))
            self.assertEqual(tail(root, plan)["selectors"]["stable"]["status"], "FAIL")
            path.write_bytes(raw)
            self.assertEqual(tail(root, plan), baseline)


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
