"""Y07 Tiny GDN: the oracle must be independent of Rust and of its own prior outputs."""

import runpy
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


class Oracle(unittest.TestCase):
    def test_gdn_native_heads_and_raw_tail(self):
        self.assertTrue((HERE / "gdn_ref.py").is_file(), "missing offline GDN reference")
        g = runpy.run_path(str(HERE / "gdn_ref.py"))
        p = g["weights"]()[0]
        x = g["formula"]()
        r = g["stations"](p, x)
        self.assertEqual(r.shape, (39,))
        self.assertEqual(r["memory"].shape, (39, 8, 32, 32))
        np.testing.assert_array_equal(r["pair"], np.tile(np.arange(8) // 2, (39, 1)))
        np.testing.assert_array_equal(r["tail"][3], r["qkv"][1:4])
        np.testing.assert_array_equal(r["tail"][0, :2], 0)
        last = np.zeros((8, 32, 32), np.float32)
        history = np.zeros((3, 512), np.float32)
        for row in r:
            history, last = g["state"]["gdn"](p, row["x"], history, last)
            np.testing.assert_allclose(row["memory"], last, atol=1e-5, rtol=1e-5)
        self.assertGreater(np.ptp(last[:, 0, 0]), 0.0)
        self.assertLess(abs(float(g["decay"](p, np.zeros(8, np.float32))[0]) - 0.26894142), 1e-7)
        self.assertLess(g["check64"](p, r), 1e-5)

    def test_immutable_reference_and_tail(self):
        g = runpy.run_path(str(HERE / "gdn_ref.py"))
        self.assertIn("seal_case", g.keys(), "reference file must include full frozen state")
        p = g["weights"]()[1]
        x = g["formula"]()
        meta, buf = g["seal_case"](p, x, None)
        self.assertEqual(len(buf), g["N"] * g["FRAME"].itemsize)
        self.assertEqual(meta["underflows"], 0)
        with self.assertRaisesRegex(ValueError, "upstream"):
            g["seal_case"](p, x, np.ones((39, 8), np.float32))
        with self.assertRaisesRegex(ValueError, "nonfinite|shape"):
            g["seal_case"](p, x[:-1], None)
        with self.assertRaisesRegex(ValueError, "nonfinite|shape"):
            g["seal_case"](p, np.full_like(x, np.nan), None)

    def test_double_precision_detects_wrong_carry(self):
        g = runpy.run_path(str(HERE / "gdn_ref.py"))
        p = g["weights"]()[2]
        rows = g["stations"](p, g["formula"]())
        rows["memory"][3, 7, 31, 31] += 1
        with self.assertRaisesRegex(ValueError, "fp64 row 3 memory"):
            g["check64"](p, rows)


class Checker(unittest.TestCase):
    def setUp(self):
        self.assertTrue((HERE / "check_gdn.py").is_file(), "GDN station comparator not implemented")
        self.c = runpy.run_path(str(HERE / "check_gdn.py"))
        g = self.c["G"]
        self.rows = g["stations"](g["weights"]()[0], g["formula"]())

    def test_first_difference_respects_time_before_field(self):
        a = self.rows.copy()
        a["memory"][3, 7, 31, 31] += 0.25
        a["qkv"][4, 19] -= 0.5
        diff, stats = self.c["compare"](a, self.rows)
        self.assertEqual((diff["row"], diff["field"], diff["index"]), (3, "memory", [7, 31, 31]))
        self.assertEqual(stats["qkv"]["errors"], 1)
        a["memory"][3] = self.rows["memory"][3]
        self.assertEqual(self.c["compare"](a, self.rows)[0]["row"], 4)

    def test_only_discrete_fields_are_exact(self):
        a = self.rows.copy()
        a["decay"][0, 0] += 1e-6
        self.assertIsNone(self.c["compare"](a, self.rows)[0])
        a["pair"][0, 0] += 1e-7
        self.assertEqual(self.c["compare"](a, self.rows)[0]["field"], "pair")

    def test_short_extra_and_nonfinite_frames_rejected(self):
        for bad in (self.rows[:-1], self.rows.view(np.float32), np.resize(self.rows, (40,))):
            with self.assertRaises(ValueError):
                self.c["compare"](bad, self.rows)
        a = self.rows.copy()
        a["delta"][0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            self.c["compare"](a, self.rows)

    def test_isolated_payload_carries_the_prior_reference_state(self):
        self.assertIn("payload", self.c.keys())
        encoded = self.c["payload"](self.rows, "isolated")
        words = np.frombuffer(encoded, "<f4").reshape(39, -1)
        np.testing.assert_array_equal(words[:, :8], self.rows["x"])
        np.testing.assert_array_equal(words[0, 8 : 8 + 1536 + 8192], 0)
        np.testing.assert_array_equal(words[3, 8 : 8 + 1536], self.rows["tail"][2].ravel())
        np.testing.assert_array_equal(
            words[3, 8 + 1536 : 8 + 1536 + 8192], self.rows["memory"][2].ravel()
        )
        for mode in ("chain", "split"):
            self.assertEqual(self.c["payload"](self.rows, mode), self.rows["x"].tobytes())

    def test_frame_and_receipt_must_both_be_complete(self):
        self.assertIn("decode", self.c.keys())
        receipt = {"layer": 0, "mode": "chain"}
        raw = b"logs\nLFGDN1:" + self.rows.tobytes()
        end = b'\nLFGEND:{"layer":0,"mode":"chain"}\n'
        self.assertEqual(self.c["decode"](raw + end, receipt).tobytes(), self.rows.tobytes())
        for bad in (
            raw,
            raw[:-1] + end,
            raw + b"x" + end,
            raw + end + end,
            raw + end.replace(b"chain", b"split"),
            end,
        ):
            with self.assertRaises(ValueError):
                self.c["decode"](bad, receipt)

    def test_untrusted_manifest_rejected_before_engine_launch(self):
        self.assertIn("prepare", self.c.keys())
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "reference.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "digest"):
                self.c["prepare"](root, "0" * 64)
            with self.assertRaisesRegex(ValueError, "manifest"):
                self.c["prepare"](root, self.c["sha"](root / "reference.json"))

    def test_interventions_must_not_leak_through_frozen_operands(self):
        self.assertIn("check_isolation", self.c.keys())
        with self.assertRaisesRegex(ValueError, "isolation"):
            self.c["check_isolation"](self.rows, self.rows)
        changed = self.rows.copy()
        for field in ("features", "tail", "gated", "output"):
            changed[field][3].flat[0] += 1
        self.c["check_isolation"](self.rows, changed)
        changed["memory"][3, 0, 0, 0] += 0.1
        with self.assertRaisesRegex(ValueError, "isolation"):
            self.c["check_isolation"](self.rows, changed)

    def test_fault_not_allowed_to_fail_at_wrong_site(self):
        self.assertIn("fault", self.c.keys())
        for mode, row in (("reverse", 0), ("drop", 3)):
            with self.assertRaisesRegex(ValueError, "first"):
                self.c["fault"](mode, None)
            with self.assertRaisesRegex(ValueError, "first"):
                self.c["fault"](mode, {"field": "qkv", "row": row})
            self.c["fault"](mode, {"field": "features", "row": row})


if __name__ == "__main__":
    unittest.main()
