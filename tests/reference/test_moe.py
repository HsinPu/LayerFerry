"""Negative controls on real Tiny activations, not synthetic success data."""
import copy
from pathlib import Path
import runpy
import unittest

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / 'models/Tiny-Qwen4'
EXE = ROOT / 'target/cpu/x86_64-pc-windows-msvc/release/layerferry.exe'


class MoeCheck(unittest.TestCase):
    def test_first_difference(self):
        api = runpy.run_path(str(Path(__file__).with_name('check_moe.py')))
        params = api['load'](MODEL)
        trace = api['capture'](EXE, MODEL, [42])
        api['check'](params, trace)
        for key in ('experts', 'weights', 'mlp_output'):
            with self.subTest(key=key):
                bad = copy.deepcopy(trace)
                bad[3][key][2] += 1
                with self.assertRaisesRegex(ValueError, rf'layer 3 {key}\[2\]'):
                    api['check'](params, bad)
        bad = copy.deepcopy(trace)
        bad[0]['mlp_output'][1] += 1e-6
        with self.assertRaisesRegex(ValueError, r'layer 0 mlp_output\[1\]'):
            api['check'](params, bad)
        for branch in ('shared_expert.down_proj.weight', 'experts.down_proj'):
            with self.subTest(branch=branch):
                broken = copy.deepcopy(params)
                broken[0][branch].fill(0)
                with self.assertRaisesRegex(ValueError, 'layer 0 mlp_output'):
                    api['check'](broken, trace)
        with self.assertRaisesRegex(ValueError, 'layer count'):
            api['check'](params, trace[:-1])


if __name__ == '__main__':
    unittest.main()
