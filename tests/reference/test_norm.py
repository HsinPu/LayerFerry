"""Y07 tests for independent embedding, normalization and first difference checking."""

import runpy
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


class Oracle(unittest.TestCase):
    def test_grouping_and_weight_transform_are_independent(self):
        path = HERE / "norm_ref.py"
        self.assertTrue(path.exists(), "missing independent RMSNorm reference")
        r = runpy.run_path(str(path))
        x = np.repeat(np.array([[0.0, 1.0, -2.0, 1e-4]], dtype="<f4"), 8, axis=1)
        w = np.tile(np.array([-0.5, 0.25], dtype="<f4"), 16)
        gamma, y = r["reference"](x, w, 8, False)
        np.testing.assert_array_equal(gamma, w + 1)
        np.testing.assert_array_equal(y[0, :8], 0.0)
        self.assertAlmostEqual(float(y[0, 8]), 0.49999975, places=6)
        self.assertAlmostEqual(float(y[0, 17]), -1.24999984, places=6)
        self.assertAlmostEqual(float(y[0, 24]), 0.04975186, places=6)
        direct, z = r["reference"](np.ones_like(x), w, 32, True)
        np.testing.assert_array_equal(direct, w)
        self.assertAlmostEqual(float(z[0, 1]), 0.249999875, places=6)
        self.assertLess(r["cross64"](x, w, 8, False, y), 1e-5)
        bad = y.copy()
        bad[0, 24] += 0.01
        with self.assertRaisesRegex(ValueError, "FP64"):
            r["cross64"](x, w, 8, False, bad)

    def test_all_text_norm_sites_and_both_embedding_sources(self):
        r = runpy.run_path(str(HERE / "norm_ref.py"))
        self.assertIn("sites", r)
        sites = r["sites"]()
        self.assertEqual(len(sites), 34)
        for group, count in ((8, 20), (32, 6), (64, 4), (128, 4)):
            self.assertEqual(sum(group == v[1] for v in sites.values()), count)
        self.assertEqual(sum(bool(v[2]) for v in sites.values()), 6)
        weights, table = r["weights"]()
        self.assertEqual(set(weights), set(sites))
        for name, (_, _, direct, _) in sites.items():
            np.testing.assert_array_equal(weights[name], float(direct))
        for source in (table, None):
            x = r["embedding"](source, [0, 42, 248319])
            self.assertEqual(x.shape, (3, 32))
            for i in (8, 16, 24):
                np.testing.assert_array_equal(x[:, i : i + 8], x[:, :8])
            self.assertFalse(np.array_equal(x[0], x[1]))
            for invalid in (-1, 248320):
                with self.assertRaisesRegex(ValueError, "vocabulary"):
                    r["embedding"](source, [invalid])

    def test_cold_reference_has_every_group_and_no_rust_dependency(self):
        r = runpy.run_path(str(HERE / "norm_ref.py"))
        self.assertIn("cold", r.keys())
        params, table = r["weights"]()
        data = r["cold"](params, table)
        self.assertEqual(set(data), set(r["sites"]()))
        for key, (width, group, direct, count) in r["sites"]().items():
            site = data[key]
            self.assertEqual(site["x"].shape, (count, width))
            self.assertEqual(site["y"].shape, (count, width))
            self.assertEqual(site["group"], group)
            self.assertEqual(site["direct"], direct)
            self.assertTrue(np.isfinite(site["y"]).all())
            self.assertLess(site["fp64_max"], 1e-5)
        first = data["layers.0.attn_hyper_connection.hc_norm"]
        np.testing.assert_array_equal(first["x"], r["embedding"](table, r["IDS"]))

    def test_fixed_synthetic_cases_cover_epsilon_and_gate(self):
        r = runpy.run_path(str(HERE / "norm_ref.py"))
        self.assertIn("synthetic", r.keys())
        items = r["synthetic"]()
        self.assertEqual(set(items), set(r["sites"]()))
        for v in items.values():
            self.assertEqual(v["x"].shape[0], 5)
            np.testing.assert_array_equal(v["y"][0], 0.0)
            self.assertAlmostEqual(float(v["y"][1, 0]), 0.9999995, places=6)
            self.assertEqual(set(v["raw"][2].tolist()), {-0.5, 0.25})
            self.assertGreater(np.ptp(v["y"][3]), 0.0)
            self.assertTrue(np.all(np.isfinite(v["y"])))
            if v["direct"]:
                self.assertAlmostEqual(float(v["gate0"][1, 0]), 0.49999975, places=6)
        self.assertTrue(
            np.array_equal(
                items["layers.0.attn_hyper_connection.hc_norm"]["x"][4], r["embedding"](None, [42])[0]
            )
        )

    def test_seal_rejects_changed_reference_inputs(self):
        r = runpy.run_path(str(HERE / "norm_ref.py"))
        self.assertIn("seal", r.keys())
        params, table = r["weights"]()
        synth = r["synthetic"]()
        bad = synth["layers.0.attn_hyper_connection.hc_norm"]
        with self.assertRaisesRegex(ValueError, "sites"):
            r["seal"]({}, params, table)
        bad["raw"] = params["layers.0.attn_hyper_connection.hc_norm"]
        bad["x"] = bad["x"][:4]
        bad["y"] = bad["y"][:4]
        bad["upstream"] = bad["y"].copy()
        bad["z"] = np.empty((0, 32), dtype="<f4")
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            r["validate"]("layers.0.attn_hyper_connection.hc_norm", bad, params)


class Checker(unittest.TestCase):
    def setUp(self):
        path = HERE / "check_norm.py"
        self.assertTrue(path.is_file(), "no checked norm comparison yet")
        self.c = runpy.run_path(str(path))

    def test_exact_gammas_and_tolerant_outputs(self):
        field = self.c["field"]
        values = [[0.0, 1.0], [-1.0, 2.0]]
        drift = [[0.0, 1.00000012], [-1.0, 2.0]]
        self.assertIsNone(field(drift, values, False)[0])
        self.assertEqual(field(drift, values, True)[0]["column"], 1)
        for bad in (
            [[0.0, 1.0]],
            [[0.0, None], [-1.0, 2.0]],
            [[0.0, float("inf")], [-1.0, 2.0]],
            [[0.0, True], [-1.0, 2.0]],
        ):
            with self.assertRaises(ValueError):
                field(bad, values, False)

    def test_earliest_site_uses_row_then_layer_then_head(self):
        key = self.c["coordinate"]
        self.assertEqual(key("layers.3.self_attn.indexer.k_layernorm", 0), (3, 0))
        self.assertEqual(key("layers.7.self_attn.q_norm", 17), (1, 1))
        self.assertEqual(key("layers.0.linear_attn.norm", 18), (2, 2))
        self.assertEqual(key("layers.0.attn_hyper_connection.hc_norm", 2), (2, 0))

    def test_wrong_digest_rejected_without_cargo(self):
        import tempfile

        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            (root / "reference.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "digest"):
                self.c["prepare"](root, "1" * 64)

    def test_frozen_operands_have_no_expected_normalization(self):
        import json

        self.assertIn("packet", self.c.keys())
        fake = {"original": {}, "formula": {}}
        for name in self.c["SPEC"]:
            fake["original"][name] = {"x": [[0.25]], "gamma": [1], "y": [[9.0]]}
            fake["formula"][name] = {"x": [[0.5]], "raw": [[0]], "y": [[7.0]]}
        obj = json.loads(self.c["packet"](fake))
        self.assertEqual(set(obj), set(self.c["SPEC"]))
        for v in obj.values():
            self.assertEqual(v, {"frozen": [[0.25]], "formula": [[0.5]], "raw": [[0]]})

    def test_faults_must_change_the_requested_row(self):
        self.assertIn("control", self.c.keys())
        x = [[1.0, 2.0], [0.0002, 0.0001]]
        for data in (x, [[0.5, 2.0], [9.0, 0.0]]):
            with self.assertRaisesRegex(ValueError, "first difference"):
                self.c["control"]("wrong_row", data, x, 1)
        self.assertEqual(self.c["control"]("wrong_row", [x[0], [0.0003, 0.0001]], x, 1)["column"], 0)

    def test_random_change_does_not_prove_epsilon_omission(self):
        self.assertIn("check_omission", self.c.keys())
        f = self.c["R"]["serial"](self.c["R"]["synthetic"]())["layers.0.attn_hyper_connection.hc_norm"]
        with self.assertRaisesRegex(ValueError, "omission"):
            self.c["check_omission"]([0.123] * 32, f, 8)

    def test_receipt_is_mandatory_and_must_match(self):
        self.assertIn("decode", self.c.keys())
        row = b'LFNORM1:{"receipt":{"id":42},"sites":{}}\n'
        self.assertEqual(self.c["decode"](row, {"id": 42})["sites"], {})
        for bad in (b"", row + row, row.replace(b"42", b"45"), row[:-6]):
            with self.assertRaises(ValueError):
                self.c["decode"](bad, {"id": 42})


if __name__ == "__main__":
    unittest.main()
