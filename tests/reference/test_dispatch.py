"""Contract and corruption tests on real Z05 batches; requires Tiny and Cargo."""
import copy
from pathlib import Path
import runpy
import unittest

D = runpy.run_path(str(Path(__file__).with_name('check_dispatch.py')))


class Dispatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.exe, cls.blocks = D['capture']()

        cls.params = D['parameters']()

    def test_tampering(self):
        fixtures = {b['kind']: b for b in self.blocks if b['layer'] == 4 and b['limit'] == 16}
        for kind,good in fixtures.items():
            D['check_batch'](good, self.params)
            for key in ('masks', 'ids', 'weights', 'router', 'slots', 'shared', 'output',
                        'shared_scale', 'remote_slots', 'remote_rows', 'model'):
                with self.subTest(kind=kind, field=key):
                    bad = copy.deepcopy(good)
                    if key == 'model':
                        bad[key] = 'wrong'
                    elif key.startswith('remote_'):
                        bad[key] += 1
                    elif key == 'shared_scale':
                        bad[key][1] = float('nan')
                    elif key == 'slots':
                        bad[key][1][7][0] += 1e-6
                    else:
                        bad[key][1][0] += 1 if key in ('masks', 'ids') else 1e-6
                    with self.assertRaisesRegex(ValueError, key):
                        D['check_batch'](bad, self.params)

    def test_reject_missing_or_repeated(self):
        for blocks in (self.blocks[:-1], self.blocks[1:] + [self.blocks[1]]):
            with self.assertRaisesRegex(ValueError, 'unique'):
                D['coverage'](blocks)

    def test_schedules(self):
        report = D['verify'](self.blocks, self.params)
        self.assertEqual(report.get('batches'), 60)
        self.assertEqual(report['slot_checks'], (39*8 + 9*2)*8*3*2)
        self.assertEqual(report['rows'], (39*8 + 9*2)*3*2)
        self.assertEqual(len(report['groups']), 12)
        for g in report['groups']:
            if g['kind'] == 'observed':
                self.assertEqual(g['rows'], 312)
            if g['local_end'] == 32:
                self.assertEqual((g['input_bytes'], g['return_bytes']), (0, 0))
            else:
                self.assertGreater(g['return_bytes'], g['input_bytes'])
                self.assertGreater(g['input_bytes'], 0)
        self.assertEqual(report['probe']['top9'], [24, 26, 19, 9, 31, 11, 13, 8, 16])
        bad = copy.deepcopy(self.blocks)
        row = next(b for b in bad if b['kind'] == 'observed' and b['limit'] == 16)
        for key in ('ids', 'inputs', 'output', 'masks', 'slots', 'shared', 'shared_scale',
                    'router', 'weights'):
            row[key].reverse()
        with self.assertRaisesRegex(ValueError, 'schedule'):
            D['verify'](bad, self.params)

    def test_trace(self):
        D['coverage'](self.blocks)
        for b in self.blocks:
            n = 9 if b['kind'] == 'fixed' else 39
            for key in ['slots', 'shared', 'router', 'shared_scale']:
                self.assertEqual(len(b.get(key, [])), n, key)
            self.assertTrue(all(len(v) == 8 for v in b['slots']))
            self.assertTrue(all(len(v) == 32 for v in b['router']))


if __name__ == '__main__':
    unittest.main()
