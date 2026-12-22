"""Y03 gate, repeated-row identity, and injected rollback at an interior observation."""

import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

C = runpy.run_path(str(Path(__file__).with_name("check_y03.py")))
R = C["R"]


class GateTest(unittest.TestCase):
    def test_receipt_counts(self):
        for mode, rows, commits in [("short", 156, 73), ("long", 278, 274)]:
            cases = C["cases"](mode)
            self.assertEqual(sum(len(points) for _, _, _, points in cases), rows)
            self.assertEqual(len(cases), commits)

    def test_false_success(self):
        proof = json.loads((SHORT / "qualification.json").read_bytes())
        events = json.loads((SHORT / "events.json").read_bytes())
        C["gate"](proof, events)
        for bad in (
            dict(proof, status="FAIL"),
            dict(proof, faults={}),
            dict(proof, samples=[]),
            dict(proof, first={"field": "logits"}),
            dict(proof, scripts={}),
            dict(proof, events=2),
        ):
            with self.assertRaises(ValueError):
                C["gate"](bad, events)
        for bad in (
            dict(events[0], errors=1),
            dict(events[0], local_index=7),
            dict(events[0], observed="0" * 64),
        ):
            with self.assertRaises(ValueError):
                C["gate"](proof, [bad, *events[1:]])

    def test_fail_closed(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(C["Z"]["C"], binary=lambda: self.fail("ran Rust")),
        ):
            out = Path(tmp) / "out"
            with self.assertRaisesRegex(ValueError, "qualification"):
                C["run"](B, SHORT, "0" * 64, out)
            self.assertFalse(out.exists())
            with self.assertRaisesRegex(ValueError, "qualification"):
                C["run"](B, REJECTED, R["sha"](REJECTED / "qualification.json"), out)
            self.assertFalse(out.exists())

    def test_rollback_interior(self):
        def inject(kind, n, row):
            if kind == "c8" and n == 11:
                row["logits"][17] += 0.1

        with tempfile.TemporaryDirectory() as tmp:
            result = C["run"](
                B, SHORT, R["sha"](SHORT / "qualification.json"), Path(tmp) / "run", inject=inject
            )
            self.assertEqual(result["status"], "FAIL")
            self.assertEqual(result["position"], 8)
            self.assertEqual(result["first"]["n"], 11)
            self.assertEqual(result["first"]["index"], 17)
            self.assertEqual(result["first"]["field"], "logits")
            self.assertEqual(result["commits"], 39 + 15 + 1)
            self.assertEqual(result["confirmed"], 39 + 39 + 10)


if __name__ == "__main__":
    B, SHORT, REJECTED = (Path(sys.argv.pop(1)).resolve() for _ in range(3))
    unittest.main()
