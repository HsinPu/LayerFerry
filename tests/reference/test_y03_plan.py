"""Y03 coverage/eligibility and upstream qualification failure controls."""

import runpy
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
Q = runpy.run_path(str(HERE / "qualify_y03.py"))


class Evidence(unittest.TestCase):
    def test_original_indices(self):
        plan = Q["schedule"]("long")
        self.assertEqual(len(plan), 135)
        self.assertEqual(plan[0], (0, 512, (256, 257, 512)))
        self.assertEqual(plan[4], (2048, 2560, (2051, 2052, 2560)))
        self.assertEqual(plan[-1], (4222, 4223, (4223,)))
        self.assertEqual(
            [n for _, end, points in plan for n in points if n != end], [256, 257, 2051, 2052]
        )
        self.assertEqual(len(Q["schedule"]("short")), 39)
        self.assertEqual(len(Q["schedule"]("cut")), 139)

    def test_never_qualify_bad_coverage(self):
        for mode in ("short", "long"):
            plan = Q["coverage"](mode)
            events = [
                {"kind": kind, "n": n, "start": start, "end": end, "errors": 0, "first": None}
                for kind, n, start, end in plan
            ]
            self.assertTrue(Q["eligible"](mode, events))
            for invalid in [
                events[:-1],
                events[::-1],
                events + [events[-1]],
                [dict(events[0], errors=1), *events[1:]],
                [dict(events[0], first={"field": "logits"}), *events[1:]],
                [dict(events[0], start=1), *events[1:]],
            ]:
                self.assertFalse(Q["eligible"](mode, invalid))


if __name__ == "__main__":
    unittest.main()
