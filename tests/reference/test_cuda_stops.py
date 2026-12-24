import copy
import runpy
import unittest
from pathlib import Path


class Stop(unittest.TestCase):
    def test_contract(self):
        checker = Path(__file__).with_name("check_cuda_stops.py")
        self.assertTrue(checker.is_file(), "no GPU stop contract")
        check = runpy.run_path(str(checker))["contract"]
        base = {
            "generated": [9, 8, 7, 6, 5, 4, 3, 2],
            "scores": [0.1] * 8,
            "states": [str(i) * 64 for i in range(1, 9)],
            "consumed": list(range(32)) + [9, 8, 7, 6, 5, 4, 3],
        }
        for n in [1, 4, 8]:
            for id_ in [248044, 248046]:
                r = {
                    "injection": [n, id_],
                    "steps": 31 + n,
                    "position": 31 + n,
                    "reason": "stop",
                    "generated": base["generated"][: n - 1] + [id_],
                    "scores": [0.1] * (n - 1) + [1e6],
                    "id": id_,
                    "consumed": base["consumed"][: 31 + n],
                    "states": base["states"][:n],
                    "state": base["states"][n - 1],
                    "sampled": list(range(32, 32 + n)),
                    "feedback_count": n - 1,
                    "last_input": base["consumed"][30 + n],
                }
                check(base, r, n, id_)
                for k, v in [
                    ("position", 32 + n),
                    ("feedback_count", n),
                    ("last_input", id_),
                    ("consumed", r["consumed"] + [id_]),
                    ("reason", "limit"),
                    ("state", "0" * 64),
                    ("scores", [0.0] * n),
                    ("injection", None),
                ]:
                    bad = copy.deepcopy(r)
                    bad[k] = v
                    with self.assertRaises(ValueError):
                        check(base, bad, n, id_)


if __name__ == "__main__":
    unittest.main()
