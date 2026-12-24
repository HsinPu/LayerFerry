import copy
import runpy
import unittest
from pathlib import Path

import numpy as np

D = runpy.run_path(str(Path(__file__).with_name("check_cuda_decode.py")))
G = D["G"]


class Decode(unittest.TestCase):
    def test_ranked_reference_only(self):
        trace = {k: np.zeros(n, "f4") for k, n in G["layout"](8).items()}
        for i in (3, 7):
            trace[f"{i}_selected_rows"] = np.arange(8, dtype="f4")
        ref = {s + "_" + k: v.copy() for s in "ab" for k, v in trace.items()}
        key = "3_selected_rows"
        ref["a_" + key] = np.array([4, 5, 6, 7, 0, 1, 2, 3, -1])
        G["compare"](trace, ref, 8)
        for bad in ([4, 5, 6, 7, 0, 1, 2, 3], [0, 1, 2, 3, 4, 5, 6, 6], [0, 1, 2, 3, 4, 5, 6, 8]):
            trace[key] = np.array(bad)
            with self.assertRaises(ValueError):
                G["compare"](trace, ref, 8)

    def test_wrong_feedback_or_state(self):
        states = [f"{i:064x}" for i in range(1, 9)]
        good = {
            "input": 42,
            "steps": 8,
            "position": 8,
            "layers": 8,
            "feedback": "device",
            "fallback": False,
            "retry_at": 4,
            "rollback": True,
            "generated": list(range(8)),
            "consumed": [42, *range(7)],
            "id": 7,
            "reason": "limit",
            "states": states,
            "state": states[-1],
        }
        D["check_steps"](good, "graph-eight-retry")
        for k, v in [
            ("consumed", [42] * 8),
            ("position", 7),
            ("steps", 7),
            ("retry_at", 3),
            ("states", states[:1] * 8),
            ("fallback", True),
            ("generated", [0] * 7 + [248044]),
            ("generated", [0] * 7 + [248046]),
        ]:
            bad = copy.deepcopy(good)
            bad[k] = v
            with self.assertRaises(ValueError):
                D["check_steps"](bad, "graph-eight-retry")


if __name__ == "__main__":
    unittest.main()
