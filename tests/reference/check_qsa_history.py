"""Y02 diagnostic: only vary the first QSA selector during the eight prompt chunks."""
import argparse
import json
from pathlib import Path
from typing import Any
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent
CHECK = runpy.run_path(str(HERE / 'check_quant_long.py'))
G, Q = CHECK['G'], CHECK['Q']


def diagnose(native, stable, out):
    references = [CHECK['reference'](native, 'native'), CHECK['reference'](stable, 'stable-index-v1')]
    output = G['fresh'](out)
    base = runpy.run_path(str(HERE / 'generate.py'))
    torch, hf = base['torch'], base['hf']
    model = base['load'](Q['MODEL'])
    hooks = base['Capture'](model)
    original = hf.select_topk_indices
    sequence = G['fixed'](4224)
    rows = []
    result = dict(references=[r['digest'] for r in references], rows=rows, interventions=0)
    calls = interventions = 0
    start = 0

    def select(scores, budget, **kwargs):
        nonlocal calls, interventions
        calls += 1
        # Indexers run at layers 3 and 7, in that order. Neither the scores
        # nor the chosen groups are overwritten. Decode always uses native.
        if calls == 1 and start < 4096:
            kwargs['deterministic'] = True
            interventions += 1
        return original(scores, budget, **kwargs)

    hf.select_topk_indices = select
    try:
        with torch.inference_mode():
            Q['install'](model, Q['oracle']()[1], torch)
            cache = None
            for start in [*range(0, 4096, 512), *range(4096, 4223)]:
                calls = 0
                n = start + (512 if start < 4096 else 1)
                hooks.values.clear()
                pred = model(input_ids=torch.tensor([sequence[start:n]], dtype=torch.int64),
                             attention_mask=torch.ones((1, n), dtype=torch.int64),
                             use_cache=True, cache=cache, logits_to_keep=1)
                cache = pred.cache
                if calls != 2 or cache.get_seq_length() != n or len(hooks.values) != 60:
                    raise ValueError(f'bad selector calls or cache at {n}')
                if n < 4096:
                    continue
                scores = pred.logits[0, -1].cpu().numpy()
                if scores.shape != (248320,) or not np.isfinite(scores).all():
                    raise ValueError('invalid logits')
                row: dict[str, Any] = dict(n=n)
                for ref in references:
                    path = ref['path'] / f'force-{n}.npz'
                    if CHECK['sha'](path) != ref['meta']['rows'][len(G['PREFIX']) + n - 4096]['sha256']:
                        raise ValueError('changed reference')
                    with np.load(path, allow_pickle=False) as data:
                        changed = []
                        for layer in (3, 7):
                            key = f'{layer}_selected_rows'
                            x, y = hooks.values[key], data['b_' + key]
                            if not np.array_equal(np.sort(x[x >= 0]), np.sort(y[y >= 0])):
                                changed.append(layer)
                        row[ref['meta']['selector']] = dict(changed=changed,
                            max_abs_logits=float(np.max(abs(scores - data['b_logits']))),
                            close=bool(np.allclose(scores, data['b_logits'], rtol=1e-5, atol=1e-5)))
                rows.append(row)
    finally:
        hf.select_topk_indices = original
    result['interventions'] = interventions
    for name in ('native', 'stable-index-v1'):
        print(name, [(r['n'], r[name]['changed']) for r in rows if r[name]['changed']],
              'max_abs_logits', max(r[name]['max_abs_logits'] for r in rows))
    with (output / 'history.json').open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    if interventions != 8 or len(rows) != 128 or any(r['stable-index-v1']['changed'] or not r['stable-index-v1']['close']
                                         for r in rows):
        raise ValueError('prompt intervention does not reproduce the stable forced path')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for arg in ('--native', '--stable', '--out'):
        parser.add_argument(arg, type=Path, required=True)
    args = parser.parse_args()
    diagnose(args.native, args.stable, args.out)
