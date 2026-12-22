"""Y11 test contract and first-divergence controls; run with python -I."""
from pathlib import Path
import runpy
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
G = runpy.run_path(str(HERE / 'quant_long.py'))


C = runpy.run_path(str(HERE / 'check_quant_long.py'))


class LongCases(unittest.TestCase):
    def test_coverage(self):
        plan = list(G['points']())
        self.assertEqual(len(plan), 261)
        self.assertEqual(len(set(plan)), len(plan))
        self.assertEqual([n for kind, n, _ in plan if kind == 'prefix'], [256, 257, 2051, 2052, 2053])
        for mode in ('force', 'greedy'):
            self.assertEqual([n for k, n, _ in plan if k == mode], list(range(4096, 4224)))
            self.assertEqual([n for k, n, cold in plan if k == mode and cold], [4096, 4223])
        self.assertEqual(G['fixed'](4224)[-1], 6297)

    def test_step_differences(self):
        # Isolate one fault per copy. Compare in forward order, not JSON key order.
        ok = {'3_selected_rows': np.array([0, 1, 2]), '3_experts': np.array([3, 8, 12]),
              'logits': np.array([.01, .02, .03], dtype=np.float32)}
        ref = dict(ok, **{'3_selected_rows': np.array([2, 0, -1, 1])})
        check = C['compare_fields']
        self.assertIsNone(check(ok, ref, {})['first'])
        for key, value, index in [('3_selected_rows', [0, 1, 4], 2),
                                  ('3_experts', [3, 8, 11], 2),
                                  ('logits', [.01, .04, .03], 1)]:
            changed = {**ok, key: np.array(value)}
            issue = check(changed, ref, {})['first']
            self.assertIsNotNone(issue, key)
            self.assertEqual((issue['field'], issue['index']), (key, index))
        corrupt = {**ok, '3_experts': np.array([3, 7, 12]), 'logits': np.zeros(3)}
        self.assertEqual(check(corrupt, ref, {})['first']['field'], '3_experts')
        for key, value in [('logits', [1., np.nan, 0.]), ('logits', [.01, .02]),
                           ('3_experts', [3., 8., 12.])]:
            with self.assertRaises(ValueError):
                check({**ok, key: np.array(value)}, ref, {})
        with self.assertRaises(ValueError):
            check({'logits': ok['logits']}, ref, {})

    def test_summary(self):
        fixed = G['fixed'](4224)
        seen = [(p, 42, .5) for p in range(4095, 4223)]
        predictions = [dict(position=p, id=token, score=v) for p, token, v in seen]
        force = dict(mode='force', model=C['MODEL_ID'], layout=G['Q']['LAYOUT'],
                     forwards=135, processed=4223, chunk=512, stop='replay_complete',
                     forced=fixed[4096:], generated=[], tail=6297, predictions=predictions)
        greedy = dict(force, mode='greedy', forced=[], generated=[42]*128, tail=None, stop='length')
        for item in (force, greedy):
            C['validate_end'](item, seen)
            for key, value in [('processed', 4224), ('forwards', 136), ('layout', G['Q']['FP32']),
                               ('predictions', predictions[:-1]), ('predictions', predictions[:1]*128),
                               ('predictions', [*predictions[:-1], dict(predictions[-1], score=.4)])]:
                with self.assertRaises(ValueError, msg=key):
                    C['validate_end']({**item, key: value}, seen)
        for bad in (dict(force, tail=None), dict(force, generated=[42]),
                    dict(greedy, generated=[42]*127), dict(greedy, forced=[42])):
            with self.assertRaises(ValueError):
                C['validate_end'](bad, seen)

    def test_manifest(self):
        seq = G['fixed'](4224)
        rows = [dict(mode=k, n=n, argmax=42, score=0.2, sha256='1'*64) for k, n, _ in G['points']()]
        data = dict(selector='native', chunk=512, cpu_threads=1, layout=G['Q']['LAYOUT'],
                    codes=G['Q']['CODES'], prompt=seq[:4096], forced=seq[4096:], rows=rows)
        C['check_plan'](data, 'native')
        for bad in (dict(data, selector='stable-index-v1'), dict(data, layout=G['Q']['FP32']),
                    dict(data, forced=seq[4095:-1]), dict(data, rows=rows[:-1]),
                    dict(data, rows=[rows[1], *rows[1:]]), dict(data, chunk=256),
                    dict(data, rows=[*rows[:-1], dict(rows[-1], argmax=248044)])):
            with self.assertRaises(ValueError):
                C['check_plan'](bad, 'native')


if __name__ == '__main__':
    unittest.main()
