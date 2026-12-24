"""Negative controls for the fixed workstation-only Y07 command surface."""

import json
import runpy
import subprocess
import sys
import unittest
from pathlib import Path


class Stations(unittest.TestCase):
    def test_bad_inputs(self):
        if __name__ != "__main__" or len(sys.argv) != 2:
            self.skipTest("provide dev.33 workstation EXE")
        for name, limit in [
            ("hc", 419460),
            ("rope", 106496),
            ("gdn", 2004290),
            ("qsa", 4342522),
            ("moe", 5065482),
            ("ple", 98260),
            ("head", 3993),
            ("stops", 11),
        ]:
            for n in (0, limit, limit + 1):
                with self.subTest(name=name, length=n):
                    p = subprocess.run(
                        [sys.argv[1], "lab", "y07", name],
                        input=bytes(n),
                        capture_output=True,
                        timeout=20,
                        check=False,
                    )
                    self.assertEqual((p.returncode, p.stdout), (2, b""))
                    self.assertEqual(json.loads(p.stderr)["argument"], "stdin")

    def test_suffix_and_missing(self):
        m = runpy.run_path(str(Path(__file__).with_name("reference") / "check_workstation_rope.py"))
        x = m["np"].ones(128, dtype="<f4")
        raw = x.tobytes() * 4
        for bad in (raw[:-1], raw[:64] + bytes(4) + raw[68:]):
            with self.assertRaisesRegex(ValueError, "suffix|length"):
                m["check"](bad, [("control", x, x)])


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
