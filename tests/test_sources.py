import runpy
import unittest
from pathlib import Path


class SourceTests(unittest.TestCase):
    def test_alias_not_relocation(self):
        p = Path(__file__).with_name("check_sources.py")
        self.assertTrue(p.exists(), "no relocation validator")
        validate = runpy.run_path(str(p))["distinct"]
        validate([[1, 2, 3], [4, 5, 6]])
        for bad in [
            [],
            [[1, 2, 3]],
            [[1, 2, 3], [1, 2, 3]],
            [[1, 2, 3], [3, 4, 5]],
            [[1, 2], [3, 4, 5]],
            [[1, 2, 3], [4, 5, 5]],
        ]:
            with self.assertRaises(ValueError):
                validate(bad)

    def test_trace(self):
        c = runpy.run_path(str(Path(__file__).with_name("check_sources.py")))
        data = [
            {
                "step": i,
                "selected": "AB"[i % 2],
                "other": "BA"[i % 2],
                "run": str(i),
                "model": c["A"]["MODEL"],
                "ids": [str(i % 2) + str(j) for j in range(3)],
                "leases": 3,
                "bytes": sum(c["SIZES"]),
                "other_opens": 0,
                "other_reads": 0,
            }
            for i in range(4)
        ]
        c["trace"](data)
        for field, bad in [
            ("leases", 2),
            ("other_opens", 1),
            ("other_reads", 1),
            ("run", "0"),
            ("model", ""),
            ("bytes", 0),
            ("selected", "A"),
            ("ids", data[0]["ids"]),
        ]:
            edit = [*data[:3], {**data[3], field: bad}]
            with self.assertRaises(ValueError):
                c["trace"](edit)
        with self.assertRaises(ValueError):
            c["trace"](data[:-1])


if __name__ == "__main__":
    unittest.main()
