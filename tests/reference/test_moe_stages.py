import runpy
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


class MoE(unittest.TestCase):
    def test_boundary_and_global_denominator(self):
        self.assertTrue((HERE / "moe_ref.py").is_file())
        route = runpy.run_path(str(HERE / "moe_ref.py"))["route"]
        p, ids, s, w = route(np.array([0.0] * 9 + [-1.0] * 23, np.float32))
        np.testing.assert_array_equal(ids, np.arange(9))
        np.testing.assert_allclose(w, 0.125, atol=1e-6)
        self.assertAlmostEqual(float(w @ np.arange(1, 9) + 1), 5.5, places=5)
        self.assertAlmostEqual(float(s), 0.45815795, places=6)
        logits = np.full(32, np.log(0.5), np.float32)
        logits[[0, 1, 2, 3, 24, 25, 26, 27]] = np.log(np.arange(8, 0, -1))
        _, _, s, w = route(logits)
        self.assertAlmostEqual(float(s), 0.75, places=6)
        self.assertAlmostEqual(float(w @ np.arange(1, 9) + 1), 13 / 3, places=5)
        logits[31] = np.inf
        with self.assertRaises(ValueError):
            route(logits)

    def test_discrete_and_shape(self):
        c = runpy.run_path(str(HERE / "check_moe_stages.py"))
        for bad in ([True] * 9, list(range(8)), [0] * 9, list(range(1, 9)) + [32], [1.0] * 9):
            with self.assertRaises(ValueError):
                c["array"]("top", bad)
        for bad in ([float("inf")], [None], [[1.0]]):
            with self.assertRaises(ValueError):
                c["array"]("den", bad)

    def test_bad_digest(self):
        import tempfile

        c = runpy.run_path(str(HERE / "check_moe_stages.py"))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "reference.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "digest"):
                c["prepare"](p, "1" * 64)

    def test_only_operands(self):
        c = runpy.run_path(str(HERE / "check_moe_stages.py"))
        item = {
            "layer": 1,
            "row": 2,
            "x": [0.0] * 8,
            "fields": {"gate": [3.0], "output": [5.0], "den": [2.0]},
        }
        self.assertEqual(c["sample"](item, True)["frozen"], {"gate": [3.0]})
        self.assertIsNone(c["sample"](item, False)["frozen"])

    def test_coverage_must_be_per_layer(self):
        path = HERE / "moe_coverage.py"
        self.assertTrue(path.is_file(), "missing per-layer coverage check")
        m = runpy.run_path(str(path))
        rows = [
            {"layer": i, "fields": {"top": list(range(r * 8, r * 8 + 8))}}
            for r in range(4)
            for i in range(8)
        ]
        self.assertEqual(m["coverage"](rows), [32] * 8)
        rows.pop()
        with self.assertRaisesRegex(ValueError, "coverage"):
            m["coverage"](rows)

    def test_first_bad_slot_is_not_replaced_by_later_layer(self):
        from copy import deepcopy

        c = runpy.run_path(str(HERE / "check_moe_stages.py"))
        fields = {k: np.zeros(shape).tolist() for k, shape in c["SHAPES"].items()}
        fields.update(top=list(range(9)), prob=[1 / 32] * 32, weights=[1 / 8] * 8, den=[0.25])
        rows: list[dict] = [{"layer": i, "row": 0, "fields": fields} for i in range(2)]
        got = [deepcopy(r) for r in rows]
        got[0]["fields"]["up"][6][21] = 1.0
        got[1]["fields"]["gate"][0][0] = 1.0
        first = c["compare"](got, rows)["first"]
        self.assertEqual((first["layer"], first["field"], first["index"]), (0, "up", [6, 21]))

    def test_receipt(self):
        c = runpy.run_path(str(HERE / "check_moe_stages.py"))
        blob = b'LFMOE1:{"receipt":{"a":1},"cases":[]}\n'
        for bad in (b"", blob + blob, blob.replace(b"1}", b"2}")):
            with self.assertRaises(ValueError):
                c["decode"](bad, {"a": 1})


if __name__ == "__main__":
    unittest.main()
