"""Independent Y11 CPU long reference. Does not start or read the Rust candidate."""
import argparse
import json
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent
Q = runpy.run_path(str(HERE / 'quant.py'))
MODEL = Q['MODEL']
PREFIX = (256, 257, 2051, 2052, 2053)
STOPS = (248044, 248046)
PROMPT = 4096
STEPS = 128
CHUNK = 512


def fixed(n):
    return [(17 * t + 42) % 8192 for t in range(n)]


def points():
    # n counts consumed positions: the final emitted ID remains pending.
    for n in PREFIX:
        yield 'prefix', n, True
    for kind in ('force', 'greedy'):
        for step in range(STEPS):
            yield kind, PROMPT + step, step in (0, STEPS - 1)


def fresh(directory):
    out = directory.resolve()
    if not directory.is_absolute() or out.is_relative_to(Q['ROOT']) or out.is_relative_to(MODEL.resolve()):
        raise ValueError('use a new absolute directory outside the checkout and model')
    out.mkdir()
    return out


def generate(directory, stable):
    out = fresh(directory)
    base = runpy.run_path(str(HERE / 'generate.py'))
    sha, torch, hf = base['sha'], base['torch'], base['hf']
    model = base['load'](MODEL)
    _, decoded = Q['oracle']()
    hooks = base['Capture'](model)
    original = hf.select_topk_indices
    cuts = []

    def select(scores, budget, **kwargs):
        last = scores[0, -1]
        valid = last[torch.isfinite(last)]
        cut = None
        if len(valid) > budget:
            ranked, order = valid.sort(descending=True, stable=True)
            edge = ranked[budget - 1]
            cut = dict(groups=len(valid), cutoff=float(edge), next=float(ranked[budget]),
                       stable_excluded=int(order[budget]), ties=torch.where(valid == edge)[0].tolist())
        cuts.append(cut)
        if stable:
            kwargs['deterministic'] = True
        return original(scores, budget, **kwargs)

    def forward(ids, total, cache=None, cached=True):
        hooks.values.clear()
        cuts.clear()
        result = model(input_ids=torch.tensor([ids], dtype=torch.int64),
                       attention_mask=torch.ones((1, total), dtype=torch.int64),
                       cache=cache, use_cache=cached, logits_to_keep=1)
        scores = result.logits[0, -1].cpu().numpy().copy()
        if scores.shape != (248320,) or len(hooks.values) != 60 or len(cuts) != 2:
            raise ValueError(f'incomplete observations at {total}')
        if cached and (result.cache is None or result.cache.get_seq_length() != total):
            raise ValueError(f'wrong cache length at {total}')
        data = dict(hooks.values, logits=scores)
        if not all(np.isfinite(x).all() for x in data.values()):
            raise ValueError(f'nonfinite reference at {total}')
        return data, result.cache

    rows = []
    meta = dict(selector='stable-index-v1' if stable else 'native', layout=Q['LAYOUT'],
                codes=Q['CODES'], files=base['EXPECTED'], modeling=base['MODELING'],
                scripts={f: sha(HERE / f) for f in ('quant_long.py', 'quant.py', 'generate.py')},
                cpu_threads=torch.get_num_threads(), chunk=CHUNK, torch=torch.__version__,
                transformers=base['transformers'].__version__, numpy=np.__version__, rows=rows)
    sequence = fixed(PROMPT + STEPS)
    meta['prompt'], meta['forced'] = sequence[:PROMPT], sequence[PROMPT:]
    hf.select_topk_indices = select
    try:
        with torch.inference_mode():
            Q['install'](model, decoded, torch)
            for kind, n, cold in points():
                if n <= PROMPT:
                    ids = sequence[:n]
                    cache = None
                    for start in range(0, n, CHUNK):
                        chunk = ids[start:start + CHUNK]
                        b, cache = forward(chunk, start + len(chunk), cache)
                else:
                    b, cache = forward(ids[-1:], n, cache)
                pred = int(b['logits'].argmax())
                if kind == 'greedy' and pred in STOPS:
                    raise ValueError(f'truncated greedy reference at {n}')
                row = dict(mode=kind, n=n, argmax=pred, score=float(b['logits'][pred]),
                           boundary_b=list(cuts))
                arrays = {'b_' + k: v for k, v in b.items()}
                if cold:
                    a, _ = forward(ids, n, cached=False)
                    arrays.update({'a_' + k: v for k, v in a.items()})
                    row['boundary_a'] = list(cuts)
                path = out / f'{kind}-{n}.npz'
                np.savez(path, **arrays)
                row['sha256'] = sha(path)
                rows.append(row)
                if kind != 'prefix':
                    ids.append(sequence[n] if kind == 'force' else pred)
                if cold:
                    print(kind, n, 'argmax', pred, flush=True)
    finally:
        hf.select_topk_indices = original
    if {key: sha(MODEL / key) for key in base['EXPECTED']} != base['EXPECTED']:
        raise ValueError('snapshot changed during generation')
    with (out / 'reference.json').open('x', encoding='utf-8') as f:
        json.dump(meta, f, allow_nan=False)
    print(meta['selector'], 'rows', len(rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stable-index', action='store_true')
    args = parser.parse_args()
    generate(args.out, args.stable_index)
