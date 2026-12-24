"""Recheck CPU evidence and reject mutated copies, never editing a sealed run."""

import json
import runpy
import shutil
import sys
import tempfile
import unittest
from pathlib import Path


class Boundaries(unittest.TestCase):
    def test_mutations(self):
        if __name__ != "__main__" or len(sys.argv) != 3:
            self.skipTest("provide BASE JOB")
        base, job = map(Path, sys.argv[1:])
        m = runpy.run_path(str(Path(__file__).with_name("workstation_suite.py")))
        p = json.loads((job / "plan.json").read_bytes())
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for path in job.glob("z0*.log"):
                shutil.copyfile(path, out / path.name)
            for key, file, fields in [
                ("z05", "z05.log", ["remote_slots", "output"]),
                ("z06", "z06.log", ["plan", "limits", "decisions"]),
                ("z07", "z07-upstream-3.log", ["group", "selected", "input"]),
            ]:
                fn = m[key + "_result"]
                args = (base, out, p) if key == "z07" else (out, p)
                target = out / file
                raw = target.read_bytes()
                self.assertEqual(fn(*args)["status"], "PASS")
                for field in fields:
                    with self.subTest(field=field):
                        lines = raw.splitlines()
                        rec = json.loads(lines[0])
                        rec[field] = -1 if field == "remote_slots" else []
                        lines[0] = json.dumps(rec).encode()
                        target.write_bytes(b"\n".join(lines))
                        with self.assertRaises((ValueError, AssertionError)):
                            fn(*args)
                        target.write_bytes(raw)
                self.assertEqual(fn(*args)["status"], "PASS")


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
