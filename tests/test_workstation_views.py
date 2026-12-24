"""Reject altered loader output without changing the reference or the three files."""

import copy
import json
import runpy
import subprocess
import sys
import unittest
from pathlib import Path


class Views(unittest.TestCase):
    def test_real_views(self):
        if __name__ != "__main__" or len(sys.argv) != 2:
            self.skipTest("requires workstation EXE")
        m = runpy.run_path(str(Path(__file__).with_name("reference") / "workstation_views.py"))

        def fetch(*args):
            return json.loads(
                subprocess.check_output([sys.argv[1], "lab", *args], cwd=m["ROOT"], timeout=60)
            )

        data = fetch("y06", "views")
        plan = fetch("cuda", "plan")
        self.assertEqual(m["check"](data, plan)["parts"], 768)
        expected = m["expected"](data["inventory"])
        for fault in ["transpose", "swap", "stride", "lexical", "missing", "duplicate", "bad_bits"]:
            with self.subTest(fault=fault):
                rows = copy.deepcopy(data["views"])
                parts = next(r["parts"] for r in rows if r["transform"] == "split_gate_up")
                if fault == "transpose":
                    rows[0]["shape"].reverse()
                if fault == "swap":
                    parts[0][2], parts[1][2] = parts[1][2], parts[0][2]
                if fault == "stride":
                    rows[0]["source_stride"][-1] = 4
                if fault == "lexical":
                    rows.sort(key=lambda r: r["key"])
                if fault == "missing":
                    rows.pop()
                if fault == "duplicate":
                    rows[-1] = rows[0]
                if fault == "bad_bits":
                    rows[0]["digest"] = "0" * 64
                with self.assertRaises(ValueError):
                    m["compare"](rows, expected)


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
