import runpy
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


class Hyper(unittest.TestCase):
    def test_lane_and_injection(self):
        oracle = HERE / "hc_ref.py"
        self.assertTrue(oracle.exists(), "missing HC reference")
        f = runpy.run_path(str(oracle))["formula"]
        x = np.zeros(32, np.float32)
        x[8:16] = 1
        z = np.zeros((4, 32), np.float32)
        weights = (np.zeros(32, np.float32), z, z.T, z)
        row = f(x, np.ones(8, np.float32), weights)
        np.testing.assert_allclose(row["mixed"], 0.125, atol=1e-6)
        np.testing.assert_array_equal(row["gate"], np.ones(4))
        np.testing.assert_array_equal(row["residual"], x + 1)
        self.assertNotIn("gate", f(x, None, (*weights[:3], None)))

    def test_isolation(self):
        c = runpy.run_path(str(HERE / "check_hc.py"))
        row = {
            "site": 0,
            "row": 1,
            "x": [1.0],
            "y": [2.0],
            "fields": {"mixed": [3.0], "norm": [4.0], "residual": [5.0]},
        }
        frozen = c["sample"](row, True)
        self.assertEqual(frozen["frozen"], {"norm": [4.0]})
        self.assertIsNone(c["sample"](row, False)["frozen"])

    def test_field_rejects_malformed(self):
        c = runpy.run_path(str(HERE / "check_hc.py"))
        for bad in ([None], [True], [np.inf], [], [1, 2]):
            with self.assertRaises(ValueError):
                c["delta"](bad, [1.0])
        self.assertEqual(c["delta"]([1.0, -1.0], [1.0, 2.0])[0], 1)

    def test_first_failure_uses_time_before_site(self):
        from copy import deepcopy

        c = runpy.run_path(str(HERE / "check_hc.py"))
        expected = [{"site": i // 9, "row": i % 9, "fields": {"mixed": [0.0]}} for i in range(18)]
        actual = deepcopy(expected)
        actual[3]["fields"]["mixed"][0] = 0.5
        actual[9]["fields"]["mixed"][0] = 0.1
        first = c["compare"](actual, expected)["first"]
        self.assertEqual((first["site"], first["row"]), ("layers.0.mlp_hyper_connection", 0))
        actual[9]["fields"].clear()
        with self.assertRaises(ValueError):
            c["compare"](actual, expected)

    def test_bad_digest_never_launches_rust(self):
        import tempfile

        c = runpy.run_path(str(HERE / "check_hc.py"))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "reference.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "digest"):
                c["run"](root, "1" * 64, root.parent / "unused-hc")

    def test_receipt(self):
        c = runpy.run_path(str(HERE / "check_hc.py"))
        raw = b'LFHC1:{"receipt":{"a":1},"cases":[]}\n'
        for data in (raw + raw, b"", raw.replace(b"1}", b"2}")):
            with self.assertRaises(ValueError):
                c["decode"](data, {"a": 1})


if __name__ == "__main__":
    unittest.main()
