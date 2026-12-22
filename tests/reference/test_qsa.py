"""Independent Y02/Y07 fixtures and failure diagnostics."""

import runpy
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R = runpy.run_path(str(HERE / "qsa_ref.py"))


class OperatorTest(unittest.TestCase):
    def test_cutoff(self):
        scores = np.ones(640, dtype=np.float32)
        scores[513:] = np.nan
        for raised, drop in [(False, 512), (True, 511)]:
            if raised:
                scores[512] = np.nextafter(np.float32(1), np.float32(2))
            for n in (2052, 2053):
                chosen = R["select"](scores, n)
                self.assertEqual(chosen.tolist(), [i for i in range(n) if i // 4 != drop])
        scores[512] = np.inf
        self.assertEqual(len(R["select"](scores, 2051)), 2051)
        with self.assertRaises(ValueError):
            R["select"](scores, 2052)
        with self.assertRaises(ValueError):
            R["select"](scores[:1], 8)

    def test_frozen_history_not_last_row(self):
        x = R["formula"](R["N"])
        history = {}
        ref = R["stations"](R["S"]["weights"]()[3], x, history=history)
        self.assertEqual(set(history), {"keys", "values", "raw", "groups"})
        for k, a in history.items():
            self.assertEqual(a.shape, (len(x) // 4 if k == "groups" else len(x), 128))
            self.assertEqual(a.dtype, np.dtype("<f4"))
        for n, row in ref.items():
            np.testing.assert_array_equal(history["keys"][n - 1], row["k"].ravel())
            np.testing.assert_array_equal(history["values"][n - 1], row["v"].ravel())
            np.testing.assert_array_equal(history["raw"][n - 1], row["raw_index"][512:])
            if n % 4 == 0:
                np.testing.assert_array_equal(history["groups"][n // 4 - 1], row["block"][0])

    def test_rotation(self):
        for width in (64, 128):
            raw = np.ones((1, width), np.float32)
            raw[0, 8:16] = 0
            for axes in [(p, p, p) for p in (0, 1, 255, 256)] + [(1, 2, 3)]:
                got = R["rotate"](raw, np.array([axes]))
                self.assertEqual(got.dtype, raw.dtype)
                for j, axis in enumerate((0, 1, 2, 0, 1, 2, 0, 1)):
                    z = np.exp(1j * axes[axis] / (10_000_000 ** (j / 8)))
                    np.testing.assert_allclose(
                        got[0, [j, j + 8]], [z.real, z.imag], rtol=1e-5, atol=1e-5
                    )
                np.testing.assert_array_equal(got[:, 16:], raw[:, 16:])

    def test_head_map_and_zero_gate(self):
        p = {k: np.zeros_like(v) for k, v in R["S"]["weights"]()[3].items()}
        q = p["q_proj.weight"].reshape(16, 128, 8)
        q[:, 0, 0] = np.arange(1, 17)
        p["v_proj.weight"][:, 0] = np.repeat([2.0, 6.0], 64)
        x = np.ones((5, 8), np.float32)
        for n, obs in R["stations"](p, x, (3, 4, 5)).items():
            self.assertEqual(obs["tail"].shape, (n % 4, 128))
            self.assertEqual(obs["mean"].size, 128 if n == 4 else 0)
            np.testing.assert_array_equal(obs["raw_qg"][:, 0], np.arange(1, 17))
            np.testing.assert_array_equal(obs["raw_qg"][:, 64:], 0)
            np.testing.assert_allclose(obs["prob"], 1 / n, atol=1e-7)
            np.testing.assert_allclose(obs["gated"][:8], 1.0, atol=1e-6)
            np.testing.assert_allclose(obs["gated"][8:], 3.0, atol=1e-6)

    def test_fp64_independent_small_attention(self):
        rng = np.random.default_rng(7)
        for i in R["LAYERS"]:
            p = R["S"]["weights"]()[i]
            x = rng.normal(size=(10, 8)).astype("f4")
            got = R["stations"](p, x, (1, 3, 4, 5, 8, 10))
            self.assertEqual(tuple(got), (1, 3, 4, 5, 8, 10))
            for n, obs in got.items():
                independent = R["small64"](p, x[:n])
                self.assertTrue(
                    {"index_q", "k", "q", "scores", "prob", "attended", "gated", "output"}
                    <= independent.keys()
                )
                for k, v in independent.items():
                    np.testing.assert_allclose(obs[k], v, rtol=1e-5, atol=1e-5, err_msg=f"{i} {n} {k}")

    def test_visible_set_and_tail(self):
        params = R["S"]["weights"]()[3]
        x = R["formula"](R["N"])
        expected = R["stations"](params, x)
        self.assertEqual(list(expected), list(R["POINTS"]))
        for n, obs in expected.items():
            rows = obs["rows"]
            self.assertEqual(len(rows), min(n // 4, 512) * 4 + n % 4)
            self.assertTrue(np.all(rows < n) and np.all(np.diff(rows) > 0))
            np.testing.assert_array_equal(
                rows[(n // 4) * 4 if n // 4 < 512 else 2048 :], obs["positions"]
            )
            self.assertEqual(obs["prob"].shape, (16, len(rows)))
            self.assertTrue(all(np.isfinite(v).all() for v in obs.values()))
            if n >= 2052:
                self.assertEqual(len(obs["scores"]), 513)
                omitted = 512 - int(np.argmin(obs["scores"][::-1]))
                self.assertEqual(set(range(n)) - set(rows), set(range(4 * omitted, 4 * omitted + 4)))

    def test_mask_is_not_a_count(self):
        rows = np.full((5, 2051), -1, dtype=np.int32)
        for n in range(1, 6):
            rows[n - 1, :n] = np.arange(n)[::-1]
        self.assertEqual(R["visible"](rows, {}), 5)
        for at, value in [((2, 0), 3), ((2, 0), 1), ((4, 0), -1), ((2, 8), -2)]:
            with self.subTest(at=at), self.assertRaises(ValueError):
                bad = rows.copy()
                bad[at] = value
                R["visible"](bad, {})


C = runpy.run_path(str(HERE / "check_qsa.py"))


class ComparisonTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = R["stations"](R["S"]["weights"]()[3], R["formula"](5), (3, 4, 5))

    def test_first_station_and_types(self):
        for n, ref in self.ref.items():
            self.assertIsNone(C["compare"](ref, ref, {}))
            for name, v in ref.items():
                if not v.size:
                    continue
                dirty = v.copy()
                dirty.flat[-1] += 1
                with self.subTest(n=n, name=name):
                    d = C["compare"](dict(ref, **{name: dirty}), ref, {})
                    self.assertIsNotNone(d)
                    self.assertEqual(d["field"], name)
                    self.assertEqual(d["coordinate"], list(np.unravel_index(v.size - 1, v.shape)))
        ref = self.ref[5]
        for dirty in (
            dict(ref, rows=ref["rows"].astype("f4")),
            dict(ref, v=ref["v"].T),
            dict(ref, q=ref["q"] * np.nan),
            dict(ref, extra=None),
        ):
            with self.assertRaises(ValueError):
                C["compare"](dirty, ref, {})

    def test_rotation_suffix_is_exact(self):
        ref = self.ref[4]
        for key in ("q", "k", "index_q", "block"):
            v = ref[key].copy()
            v[0, 16] = np.nextafter(v[0, 16], np.float32(100))
            d = C["compare"](dict(ref, **{key: v}), ref, {})
            self.assertIsNotNone(d)
            self.assertEqual(d["coordinate"], [0, 16])

    def test_two_distinct_faults(self):
        ref = self.ref[5]
        row = dict(ref, gate=ref["raw_qg"].reshape(-1)[1024:].reshape(16, 64), q=ref["q_norm"])
        self.assertEqual(C["compare"](row, ref, {})["field"], "q")

    def test_mask_digest(self):
        n = 2053
        all_rows = {p: {"rows": np.arange(p)[:2048]} for p in (2052, 2053)}
        all_rows[n]["rows"] = np.append(all_rows[n]["rows"], 2052)
        fields = C["mask_digest"](all_rows)
        expected = bytes([1]) * (2051 * 2052 // 2) + (bytes([1]) * 2048 + bytes(4)) * 2 + bytes([1])
        self.assertEqual(fields, R["W"]["digest"](expected))
        all_rows[n]["rows"][-1] = 2053
        with self.assertRaises(ValueError):
            C["mask_digest"](all_rows)

    def test_bad_receipts_and_malformed_arrays(self):
        ref = self.ref[5]
        frame = {
            "layer": 3,
            "n": 5,
            "rows": ref["rows"].tolist(),
            "detail": {k: v.flatten().tolist() for k, v in ref.items() if k != "rows"},
        }
        self.assertIsNone(C["compare"](C["decode"](frame, 3, 5, ref), ref, {}))
        for bad in (
            dict(frame, n=6),
            dict(frame, layer=7),
            dict(frame, rows=[0, 1, 2, 3, 4.5]),
            dict(frame, rows=[0, 1, 2, 3, True]),
            dict(frame, detail=dict(frame["detail"], prob=[])),
            dict(frame, detail=dict(frame["detail"], rows=[0, 1, 2, 3, 4])),
        ):
            with self.assertRaises(ValueError):
                C["decode"](bad, 3, 5, ref)

    def test_station_pack_and_isolated_suffix(self):
        x = R["formula"](R["N"])
        history = {}
        ref = R["stations"](R["S"]["weights"]()[3], x, history=history)
        payload = C["injections"](history, ref)
        self.assertTrue(payload.startswith(history["keys"].tobytes()))
        self.assertEqual(np.frombuffer(payload[-4:], dtype="<f4")[0], 2052)
        self.assertLess(len(payload), 8 << 20)
        # In single-station mode, suffix equality is with the frozen input, not a nearby Rust value.
        row = ref[4]
        tiny = row["q_norm"].copy()
        tiny[0, 19] = np.nextafter(tiny[0, 19], np.float32(10))
        actual = dict(row, q_norm=tiny)
        self.assertEqual(C["compare"](actual, row, {})["field"], "q")
        self.assertIsNone(C["compare"](actual, row, {}, isolated=True))

    def test_checksum_and_coverage(self):
        with self.assertRaises(ValueError):
            C["validate_manifest"]({})
        with self.assertRaises(ValueError):
            C["unpack"](b"not an npz", "formula", 3)

    def test_cutoff_gap_is_not_tolerance(self):
        scores = np.ones(513, np.float32)
        self.assertIsNone(C["cutoff"](scores[:512]))
        self.assertEqual(C["cutoff"](scores), {"last": 511, "next": 512, "gap": 0.0, "ties": 513})
        scores[0] = np.nextafter(scores[0], np.float32(0))
        decision = C["cutoff"](scores)
        self.assertEqual(decision["last"], 512)
        self.assertEqual(decision["next"], 0)
        self.assertEqual(decision["gap"], 1 - float(scores[0]))

    def test_negative_controls(self):
        obs = R["stations"](R["S"]["weights"]()[7], R["formula"](2053))
        faults = C["faults"](obs)
        self.assertEqual(
            set(faults),
            {
                "axis_swap",
                "position_reset",
                "group_end",
                "cos_sin_swap",
                "tail_rotation",
                "tail_repeated",
                "future",
                "gate_half",
                "kv_head",
                "zero_attention",
            },
        )
        self.assertEqual(faults["axis_swap"]["field"], "index_q")
        self.assertEqual(faults["position_reset"]["field"], "q")
        self.assertEqual(faults["group_end"]["field"], "block")
        self.assertEqual(faults["cos_sin_swap"]["field"], "block")
        self.assertEqual(faults["tail_repeated"]["field"], "positions")
        self.assertEqual(faults["future"]["field"], "rows")


if __name__ == "__main__":
    unittest.main()
