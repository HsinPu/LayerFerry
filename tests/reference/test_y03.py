"""Short real-model controls for the Y03 reference, including interior observations."""

import runpy
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
Y = runpy.run_path(str(HERE / "y03_oracle.py"))


class OracleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Y["Observer"](stable=True)

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()

    def test_original_rows(self):
        eng = self.engine
        rows, cache = eng.step(0, 10, None, (1, 3, 4, 7, 10))
        self.assertEqual(list(rows), [1, 3, 4, 7, 10])
        self.assertEqual(cache.get_seq_length(), 10)
        self.assertEqual(len(rows[1]), 61)
        for n, row in rows.items():
            expected = eng.cold(n)
            self.assertEqual(len(expected), 70)
            self.assertEqual(Y["compare"](row, expected, n, state=False)["errors"], 0)
        self.assertEqual(
            Y["compare"](dict(rows[10], **Y["R"]["state"](cache, 10)), expected, 10)["errors"], 0
        )

    def test_real_faults(self):
        faults = self.engine.faults()
        self.assertEqual(set(faults), {"clear_layer", "old_id", "zero_position"})
        for event in faults.values():
            self.assertEqual(event["last_good"], 3)
            self.assertEqual(event["n"], 4)
            self.assertGreater(event["errors"], 0)

    def test_only_future_padding_changes(self):
        measure = runpy.run_path(str(HERE / "check_y03_width.py"))["measure"]
        t = self.engine.t
        scores = t.zeros(513)
        padded = t.cat((scores, t.full((127,), float("-inf"))))
        data = measure(self.engine, scores, padded)
        self.assertEqual(data["cold_stable"], [512])
        self.assertEqual(data["padded_stable"], [512])
        self.assertEqual(data["interior_stable"], [512])
        self.assertEqual(data["ties_at_zero"], 513)
        self.assertTrue(data["same_scores"])
        for bad in (0.0, float("nan"), float("inf")):
            padded[-1] = bad
            with self.assertRaises(ValueError):
                measure(self.engine, scores, padded)

    def test_bad_boundaries(self):
        for points in [(7,), (3, 3, 5), (6, 5), (0, 5), ()]:
            with self.assertRaises(ValueError):
                self.engine.step(0, 5, None, points)
        with self.assertRaises(ValueError):
            self.engine.step(1, 5, None, (5,))
        _, cache = self.engine.step(0, 3, None, (3,))
        with self.assertRaises(ValueError):
            self.engine.step(2, 4, cache, (4,))
        self.assertEqual(cache.get_seq_length(), 3)

    def test_padding_and_shadows(self):
        data = self.engine.cold(7)
        keys = data["qsa_keys"].copy()
        keys[0, 0, 63] += 1
        bad = Y["compare"](dict(data, qsa_keys=keys), data, 7)
        self.assertEqual(bad["first"]["field"], "qsa_keys")
        self.assertEqual(bad["first"]["index"], 63)
        for bad_id in (-2, 7, 0):
            indices = data["3_selected_rows"].copy()
            indices[indices == -1] = bad_id
            with self.assertRaises(ValueError):
                Y["compare"](dict(data, **{"3_selected_rows": indices}), data, 7)
        scores = data["logits"].copy()
        scores[73] = np.inf
        with self.assertRaises(ValueError):
            Y["compare"](dict(data, logits=scores), data, 7)


if __name__ == "__main__":
    unittest.main()
