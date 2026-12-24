"""Independently replay a sealed Y11 short capture and reject altered fields."""

import json
import runpy
import sys
import unittest
from pathlib import Path


class Short(unittest.TestCase):
    def test_replay(self):
        if __name__ != "__main__" or len(sys.argv) != 2:
            self.skipTest("pass a workstation Y11 short evidence directory")
        folder = Path(sys.argv[1])
        m = runpy.run_path(str(Path(__file__).with_name("reference") / "workstation_q8.py"))
        raw = (folder / "capture.bin").read_bytes()
        report = json.loads((folder / "report.json").read_bytes())
        words, decoded = m["Q"]["oracle"]()
        refs = m["Q"]["evaluate"](decoded)

        def verify(frame):
            return m["check"](frame, words, decoded, refs)

        self.assertEqual(
            verify(raw),
            {k: v for k, v in report.items() if k not in ("frame", "exe", "checker", "status")},
        )
        for key in ("packed", "decoded", "matvec", "generated", "resident", "layout", "rows"):
            with self.subTest(key=key):
                obj = json.loads(raw[5:])
                v = obj[key]
                if isinstance(v, str):
                    obj[key] = ("1" if v[0] == "0" else "0") + v[1:]
                elif isinstance(v, list):
                    v.pop()
                else:
                    obj[key] += 1
                with self.assertRaises(ValueError):
                    verify(b"LFQ8:" + json.dumps(obj).encode())
        for bad in [raw[5:], raw + raw]:
            with self.assertRaises(ValueError):
                verify(bad)


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
