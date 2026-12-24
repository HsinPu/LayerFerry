import copy
import runpy
import unittest
from pathlib import Path

M = runpy.run_path(str(Path(__file__).with_name("check_cuda_matrix.py")))


class Pair(unittest.TestCase):
    def test_capture_both_paths(self):
        self.assertEqual(
            [a for a in M["ACTIONS"] if a.startswith("graph-long")], ["graph-long", "graph-long-retry"]
        )

    def test_rollback_proof(self):
        self.assertIn("check_pair", M)
        a, b, c = ("1" * 64, "2" * 64, "3" * 64)
        normal = {
            "boundary": {
                "position": 4159,
                "before": a,
                "restored": a,
                "committed": b,
                "input": 42,
                "discard": None,
            },
            "consumed": [42] * 4223,
            "rollback": False,
            "retry_at": None,
        }
        for k in M["EQUAL"]:
            normal.setdefault(k, "same")
        retry = copy.deepcopy(normal)
        retry.update(rollback=True, retry_at=4159)
        retry["boundary"]["discard"] = {"dirty": c, "live": a, "position": 4159, "layers": 4}
        M["check_pair"](normal, retry)
        for k, v in [("dirty", a), ("layers", 8), ("live", c), ("position", 4160)]:
            bad = copy.deepcopy(retry)
            bad["boundary"]["discard"][k] = v
            with self.assertRaises(ValueError):
                M["check_pair"](normal, bad)
        for k in ["before", "restored", "committed", "input"]:
            bad = copy.deepcopy(retry)
            bad["boundary"][k] = c
            with self.assertRaises(ValueError):
                M["check_pair"](normal, bad)
        for k in M["EQUAL"]:
            bad = copy.deepcopy(retry)
            bad[k] = "different"
            with self.assertRaises(ValueError):
                M["check_pair"](normal, bad)


if __name__ == "__main__":
    unittest.main()
