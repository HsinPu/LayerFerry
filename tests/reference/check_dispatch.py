"""Z05: independently replay two logical CPU destinations on captured Tiny MoE inputs."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import runpy
import subprocess

import numpy as np

HERE = Path(__file__).resolve().parent
Q = runpy.run_path(str(HERE / 'quant.py'))
MOE = runpy.run_path(str(HERE / 'check_moe.py'))
MODEL = '74bfd7f35cdb65070ed6c61a334c56d3e4fc4e198c0ef1f3f853234771e39805'
LAYOUTS = {Q['FP32']: 'fp32', Q['LAYOUT']: 'q8_down'}
LIMITS = (32, 24, 16)


def capture():
    build = subprocess.run(['cargo', 'test', '--release', '--no-default-features', '--frozen',
                            '--lib', '--no-run', '--message-format=json'],
                           cwd=Q['ROOT'], check=True, stdout=subprocess.PIPE, timeout=180)
    artifacts = [json.loads(line) for line in build.stdout.splitlines()]
    exe, = [Path(a['executable']) for a in artifacts if a.get('executable') and a['profile']['test']]
    digest = hashlib.sha256(exe.read_bytes()).hexdigest()
    name = 'runtime::executor::diagnostics::dispatch::z05_real_experts'
    data = subprocess.run([str(exe), '--ignored', '--exact', name, '--nocapture'],
                          cwd=Q['ROOT'], env=dict(os.environ, LF_Z05='1'),
                          stdout=subprocess.PIPE, check=True, timeout=180)
    if digest != hashlib.sha256(exe.read_bytes()).hexdigest():
        raise ValueError('test executable changed')
    return digest, [json.loads(line.split(b'LFZ05:', 1)[1]) for line in data.stdout.splitlines()
                    if b'LFZ05:' in line]


def coverage(blocks):
    expected = set(itertools.product(LAYOUTS, ('observed',), range(8), LIMITS))
    expected.update(itertools.product(LAYOUTS, ('fixed',), (0, 4), LIMITS))
    actual = [(r['layout'], r['kind'], r['layer'], r['limit']) for r in blocks]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError(f'expected {len(expected)} unique dispatch batches, got {len(actual)}')


def parameters():
    layers = MOE['load'](Q['MODEL'])
    _, down = Q['oracle']()
    mixed = [{**p, 'experts.down_proj': d} for p, d in zip(layers, down, strict=True)]
    return {Q['FP32']: layers, Q['LAYOUT']: mixed}


# Row zero of a fixed batch still uses the real gate; overrides start at row 1.
FORCED = [[*range(7), last] for last in (24, 15, 16, 23, 31)] + [
    list(range(24, 32)), [*range(4), *range(24, 28)], [0, *range(24, 31)]]
PROBE = ((37 * np.arange(8, dtype=np.float32) + 11) % 127 - 63) / 64


def reference(p, x, forced):
    router = p['gate.weight'] @ x
    if forced is None:
        prob = np.exp(router - router.max())
        prob /= prob.sum()
        ids = np.argsort(-prob, kind='stable')[:8]
        mass = prob[ids]
    else:
        ids = np.array(forced)
        mass = np.arange(8, 0, -1, dtype=np.float32)
    weights = mass / mass.sum()
    gate, up = np.split(p['experts.gate_up_proj'][ids] @ x, 2, axis=-1)
    activation = (gate / (1 + np.exp(-gate))) * up
    slots = np.einsum('ijk,ik->ij', p['experts.down_proj'][ids], activation)
    gate = p['shared_expert.gate_proj.weight'] @ x
    up = p['shared_expert.up_proj.weight'] @ x
    scale = 1 / (1 + np.exp(-(p['shared_expert_gate.weight'] @ x)[0]))
    shared = (p['shared_expert.down_proj.weight'] @ (gate / (1 + np.exp(-gate)) * up)) * scale
    return dict(router=router, ids=ids, weights=weights, slots=slots, shared_scale=scale,
                shared=shared, output=weights @ slots + shared)


def compare(key, actual, expected, where):
    a, b = np.asarray(actual), np.asarray(expected)
    if a.shape != b.shape or a.dtype.kind not in 'fiu' or not np.isfinite(a).all():
        raise ValueError(f'{where} {key}: invalid type, shape or value')
    if b.dtype.kind in 'iu':
        ok = (a == b) & (a.dtype.kind in 'iu')
    else:
        atol = 1e-7 if key in ('weights', 'shared_scale', 'router') else 1e-8
        ok = np.isclose(a, b, rtol=1e-5, atol=atol)
    if not ok.all():
        index = tuple(np.argwhere(~ok)[0].tolist())
        raise ValueError(f'{where} {key}{index}: {a[index]} expected {b[index]}')
    return float(np.abs(a-b).max())


def check_batch(block, params):
    layout, layer, limit = block['layout'], block['layer'], block['limit']
    fixed = block['kind'] == 'fixed'
    name = LAYOUTS[layout]
    where = f"{name} {block['kind']} L{layer} local={limit}"
    if block['model'] != MODEL:
        raise ValueError(f'{where} model')
    p = params[layout][layer]
    n = len(FORCED) + 1 if fixed else 39
    x = np.asarray(block['inputs'], dtype=np.float32)
    if x.shape != (n, 8) or not np.isfinite(x).all() or (fixed and not (x == PROBE).all()):
        raise ValueError(f'{where} inputs')
    refs = [reference(p, v, FORCED[i-1] if fixed and i else None) for i, v in enumerate(x)]
    maxima = {k: compare(k, block[k], [r[k] for r in refs], where) for k in refs[0]}
    # Summing eight FP32 masses and dividing once costs at most a few ULPs.
    # Independent check: a displaced probability may still pass elementwise rtol.
    weights = np.asarray(block['weights'], dtype=np.float64)
    if (weights < 0).any() or (np.abs(weights.sum(axis=1) - 1) > 5*np.finfo(np.float32).eps).any():
        raise ValueError(f'{where} weights: invalid total')
    remote = np.stack([r['ids'] for r in refs]) >= limit
    mask = remote @ (1 << np.arange(8))
    compare('masks', block['masks'], np.stack([255 ^ mask, mask], axis=1), where)
    rows, slots = int(remote.any(axis=1).sum()), int(remote.sum())
    compare('remote_slots', block['remote_slots'], slots, where)
    compare('remote_rows', block['remote_rows'], rows, where)
    return dict(precision=name, kind=block['kind'], layer=layer, local_end=limit,
                rows=n, remote_rows=rows, remote_slots=slots, max_abs=maxima)


def verify(blocks, params):
    coverage(blocks)
    schedules = {}
    groups = {}
    maxima = {}
    for block in blocks:
        key = block['layout'], block['kind'], block['layer']
        first = schedules.setdefault(key, block)
        for k in ('inputs', 'ids', 'weights', 'router', 'slots', 'shared_scale', 'shared', 'output'):
            if first[k] != block[k]:
                raise ValueError(f'schedule changed {key} {k}, limit={block["limit"]}')
        stats = check_batch(block, params)
        label = stats['precision'], stats['kind'], stats['local_end']
        group = groups.setdefault(label, dict(precision=label[0], kind=label[1], local_end=label[2],
                                              rows=0, remote_rows=0, remote_slots=0))
        for k in ('rows', 'remote_rows', 'remote_slots'):
            group[k] += stats[k]
        for k, v in stats['max_abs'].items():
            maxima[k] = max(maxima.get(k, 0.), v)
    for group in groups.values():
        # Logical FP32 vector payload, not measured transport or process memory.
        group['input_bytes'] = 32 * group['remote_rows']
        group['return_bytes'] = 32 * group['remote_slots']
    probe = schedules[(Q['FP32'], 'fixed', 0)]
    scores = np.array(probe['router'][0], dtype=np.float32)
    top = np.argsort(-scores, kind='stable')[:9]
    expected = np.argsort(-(params[Q['FP32']][0]['gate.weight'] @ PROBE), kind='stable')[:9]
    compare('top9', top, expected, 'layer 0 probe')
    probe_stats = dict(top9=top.tolist(), logit_gap=float(scores[top[7]]-scores[top[8]]),
                       first_weight=probe['weights'][0][0])
    rows = sum(g['rows'] for g in groups.values())
    return dict(batches=len(blocks), rows=rows, slot_checks=rows*8, max_abs=maxima,
                probe=probe_stats, groups=list(groups.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, help='fresh absolute JSON file outside the checkout')
    args = parser.parse_args()
    path = args.report
    if path is not None and (not path.is_absolute() or path.exists() or not path.parent.is_dir()
                             or path.resolve().is_relative_to(Q['ROOT'])
                             or path.resolve().is_relative_to(Q['MODEL'].resolve())):
        parser.error('use a fresh absolute report path outside the checkout and model')
    params = parameters()
    digest, blocks = capture()
    report = verify(blocks, params)
    report.update(test_exe=digest, model_id=MODEL, weights_sha256=MOE['WEIGHTS'],
                  codes_sha256=Q['CODES'], layouts=LAYOUTS, numpy=np.__version__,
                  scope='Z05 CPU Tiny MoE replay; logical vector bytes only',
                  scripts={name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
                           for name in ('check_dispatch.py', 'check_moe.py', 'quant.py')})
    data = json.dumps(report, allow_nan=False)
    if path is not None:
        with path.open('x', encoding='utf-8') as f:
            f.write(data + '\n')
    print(data)


if __name__ == '__main__':
    main()
