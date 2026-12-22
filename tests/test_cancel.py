import runpy
import unittest
from pathlib import Path


class Cancellation(unittest.TestCase):
    def test_only_cancelled_and_drained(self):
        path = Path(__file__).with_name("check_cancel.py")
        self.assertTrue(path.is_file(), "missing cancellation receipt validator")
        validate = runpy.run_path(str(path))["validate"]
        good = {
            "status": "BLOCKED",
            "inner_exit": 130,
            "outer_exit": 3,
            "error": {"category": "CANCELLED", "code": "USER_CANCELLED", "outer_exit": 3},
            "model_id": None,
            "inventory": None,
            "cleanup": dict.fromkeys(
                ["pending_reads", "pending_cancels", "source_leases", "input_handles"], 0
            ),
        }
        validate(good, 3)
        for k, v in [
            ("status", "PASS"),
            ("inner_exit", 0),
            ("outer_exit", 1),
            ("model_id", "stale"),
            ("inventory", {}),
            ("error", {"code": "TIMEOUT"}),
            ("cleanup", {}),
            ("cleanup", {**good["cleanup"], "source_leases": 1}),
            ("cleanup", {**good["cleanup"], "pending_reads": False}),
        ]:
            with self.subTest(field=k), self.assertRaises(ValueError):
                validate({**good, k: v}, 3)
        with self.assertRaises(ValueError):
            validate(good, 0)


if __name__ == "__main__":
    unittest.main()
