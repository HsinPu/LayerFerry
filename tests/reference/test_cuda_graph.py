import runpy
import unittest
from pathlib import Path

import numpy as np

H = runpy.run_path(str(Path(__file__).with_name("check_cuda_graph.py")))


class Faults(unittest.TestCase):
    def setUp(self):
        self.trace = {k: np.zeros(n, dtype="<f4") for k, n in H["layout"]().items()}
        self.ref = {s + "_" + k: v.copy() for s in "ab" for k, v in self.trace.items()}

    def test_missing_layer(self):
        self.trace.pop("5_residual")
        with self.assertRaisesRegex(ValueError, "coverage"):
            H["compare"](self.trace, self.ref)

    def test_discrete_fields(self):
        for k in ["ple_rows", "3_selected_rows", "7_selected_rows", "2_experts"]:
            with self.subTest(key=k):
                self.trace[k][0] = 1e-8
                with self.assertRaisesRegex(ValueError, k):
                    H["compare"](self.trace, self.ref)
                self.trace[k][0] = 0

    def test_both_sides(self):
        self.ref["b_6_mlp_input"][2] = 0.03
        with self.assertRaisesRegex(ValueError, "b 6_mlp_input 2"):
            H["compare"](self.trace, self.ref)

    def test_truncated_even_if_reference_short(self):
        for v in (self.trace, self.ref):
            for k in v:
                if k.endswith("logits"):
                    v[k] = v[k][:10]
        with self.assertRaisesRegex(ValueError, "logits"):
            H["compare"](self.trace, self.ref)

    def test_hidden_nan(self):
        self.trace["1_attention_output"][0] = np.nan
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            H["compare"](self.trace, self.ref)

    def test_missing_state(self):
        with self.assertRaises(ValueError):
            H["state_pin"]("")
        with self.assertRaises(ValueError):
            H["state_pin"]("0" * 64)


if __name__ == "__main__":
    unittest.main()
