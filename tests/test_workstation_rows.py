"""Mutate in memory only. Requires the completed workstation logs."""

import json
import runpy
import sys
import unittest
from pathlib import Path


class Rows(unittest.TestCase):
    def test_reject(self):
        if __name__ != "__main__" or len(sys.argv) != 2:
            self.skipTest("provide job")
        here = Path(__file__).parent / "reference"
        job = Path(sys.argv[1])
        plan = json.loads((job / "plan.json").read_bytes())
        sources = runpy.run_path(str(here / "workstation_sources.py"))
        model = here.parents[1] / "models/Tiny-Qwen4"
        for field in ("files", "exit", "body"):
            data = json.loads((job / "bad-source.json").read_bytes())
            data[3][field] = {"code": "BAD", "category": "MODEL"} if field != "exit" else 0
            with self.assertRaises(ValueError):
                sources["check"](data, model, plan)
        verify = runpy.run_path(str(here / "workstation_rows.py"))["verify"]
        rows = (job / "all-rows.log").read_bytes().splitlines()
        tokens = json.loads((job / "y07-stops.json").read_bytes())["cases"][0]["tokens"]
        for i, field in [
            (0, "sha"),
            (0, "best"),
            (1, "processed"),
            (4, "ple"),
            (6, "ticket"),
            (7, "position"),
        ]:
            lines = rows.copy()
            r = json.loads(lines[i])
            r[field] = -1
            lines[i] = json.dumps(r).encode()
            with self.assertRaises(ValueError):
                verify(b"\n".join(lines), plan, tokens)
        with self.assertRaises(ValueError):
            verify(b"\n".join(rows[:12]), plan, tokens)


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
