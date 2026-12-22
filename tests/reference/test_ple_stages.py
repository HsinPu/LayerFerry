import runpy
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


class Ple(unittest.TestCase):
    def test_signed_floor(self):
        p = HERE / "ple_ref.py"
        self.assertTrue(p.exists(), "no independent PLE stages")
        h = runpy.run_path(str(p))
        s = np.array([-4.0, -1e-8, 0.0, 1e-8, 4.0], np.float32)
        np.testing.assert_allclose(
            h["gates"](s), [0.11920292, 0.49975, 0.5, 0.50025, 0.88079708], atol=1e-7
        )
        with self.assertRaises(ValueError):
            h["gates"](np.array([np.inf]))

    def test_zero_and_separator(self):
        h = runpy.run_path(str(HERE / "ple_ref.py"))
        self.assertEqual(h["window"](2), [42, 0, 7])
        self.assertEqual(h["window"](5), [248044, 11, 248046])
        self.assertEqual(h["window"](6), [0, 248044, 248044])

    def test_prior_not_current_history(self):
        c = runpy.run_path(str(HERE / "check_ple_stages.py"))
        rows = [
            {"x": [0.0] * 32, "fields": {"history": [[i + 1.0] * 32] * 9, "output": [9.0] * 32}}
            for i in range(10)
        ]
        data = c["packet"](rows, "isolated")["frozen"]
        self.assertNotIn("output", data[0])
        self.assertNotIn("history", data[0])
        self.assertEqual(data[0]["prior"][0][0], 0)
        self.assertEqual(data[3]["prior"][0][0], 3.0)
        self.assertIsNone(c["packet"](rows, "chain")["frozen"])

    def test_padding_fault_resets_older_token(self):
        c = runpy.run_path(str(HERE / "check_ple_stages.py"))
        self.assertEqual(c["zero_window"](1), [248044, 7, 248044])
        self.assertEqual(c["zero_window"](2), [42, 248044, 248044])
        self.assertEqual(c["zero_window"](4), [11, 248046, 42])

    def test_capture_requires_single_receipt(self):
        c = runpy.run_path(str(HERE / "check_ple_stages.py"))
        raw = b'LFPLE1:{"receipt":{"a":1}}\n'
        for bad in (b"", raw + raw, raw.replace(b"1}", b"2}")):
            with self.assertRaises(ValueError):
                c["decode"](bad, {"a": 1})

    def test_fault_identity(self):
        c = runpy.run_path(str(HERE / "check_ple_stages.py"))
        for mode in ("swap", "zero"):
            for bad in (None, {"row": 4, "field": "bits"}, {"row": 0, "field": "conv"}):
                with self.assertRaises(ValueError):
                    c["fault"](mode, bad)

    def test_shapes(self):
        c = runpy.run_path(str(HERE / "check_ple_stages.py"))
        for key, v in [
            ("rows", [0.0] * 16),
            ("bits", [65536] * 16),
            ("scores", [0.0, None, 0.0, 0.0]),
            ("history", [[0] * 32] * 8),
            ("conv", [np.inf] * 32),
        ]:
            with self.assertRaises(ValueError):
                c["array"](key, v)

    def test_bad_digest(self):
        import tempfile

        c = runpy.run_path(str(HERE / "check_ple_stages.py"))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            (path / "reference.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "digest"):
                c["prepare"](path, "1" * 64)


if __name__ == "__main__":
    unittest.main()
