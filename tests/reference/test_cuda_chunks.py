import runpy
import unittest
from pathlib import Path

M = runpy.run_path(str(Path(__file__).with_name("check_cuda_matrix.py")))


class Chunks(unittest.TestCase):
    def test_spans(self):
        self.assertTrue({"graph-chunk127", "graph-chunk512"} <= set(M["ACTIONS"]))
        for size in (127, 512):
            ends = list(range(size, 4096, size)) + [4096]
            result = {"chunk": size, "prefill_commits": ends}
            check = M["check_spans"]
            check(result, 4096, size)
            for bad in [
                ends[:-1],
                ends + [4096],
                ends[::-1],
                list(range(1, 4097)),
                [size + 1, *ends[1:]],
            ]:
                with self.assertRaises(ValueError):
                    check(dict(result, prefill_commits=bad), 4096, size)


if __name__ == "__main__":
    unittest.main()
