"""Validate the matrix using a real plan and its sealed diagnostic data."""

import copy
import json
import runpy
import sys
import unittest
from pathlib import Path


class Matrix(unittest.TestCase):
    def test_coverage(self):
        if __name__ != "__main__" or len(sys.argv) != 2:
            self.skipTest("supply a completed workstation directory")
        root = Path(sys.argv[1])
        cases = json.loads((root / "plan.json").read_bytes())["spec"]["cases"]
        result = json.loads((root / "summary.json").read_bytes())
        module = Path(__file__).with_name("workstation_matrix.py")
        self.assertTrue(module.is_file(), "missing matrix")
        fn = runpy.run_path(str(module))["matrix"]
        report = fn(cases, result)
        self.assertEqual(len(report), 36)
        self.assertEqual(report["rust-y03-native"]["blocked_by"], ["y03-native"])
        self.assertEqual(report["stable"]["status"], "PASS")
        self.assertEqual(report["native-tail"]["status"], "FAIL")
        self.assertEqual(report, fn(cases[::-1], result))
        for bad in (
            cases[:-1],
            cases + cases[:1],
            [dict(cases[0], depends=["p1"]), *cases[1:]],
            [dict(cases[0], repeat=True), *cases[1:]],
            [dict(cases[0], depends=["unknown"]), *cases[1:]],
        ):
            with self.assertRaises(ValueError):
                fn(bad, result)
        for name in ("z05.log", "cold-native-b.log", "y07-replay-4.log"):
            bad = copy.deepcopy(result)
            del bad["files"][name]
            with self.assertRaises(ValueError):
                fn(cases, bad)
        bad = copy.deepcopy(result)
        bad["y07_rope"]["status"] = "FAIL"
        r = fn(cases, bad)
        for key in ("y07-qsa", "z07", "native-tail", "all-rows"):
            self.assertEqual(r[key]["status"], "BLOCKED")
        self.assertEqual(r["native-tail"]["observed"], "FAIL")
        self.assertEqual(r["z05"]["status"], "PASS")


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
