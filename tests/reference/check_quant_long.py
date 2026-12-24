"""Compare one Rust Y11 trace to both independent long references, never to FP32 as the oracle."""
import argparse
import hashlib
import io
import threading
import json
import os
from pathlib import Path
import runpy
import subprocess
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
G = runpy.run_path(str(HERE / 'quant_long.py'))
Q = G['Q']
MODEL_ID = '74bfd7f35cdb65070ed6c61a334c56d3e4fc4e198c0ef1f3f853234771e39805'
TARGET = 'runtime::executor::diagnostics::quant::long::y11_mixed_long'
PLAN = list(G['points']())
CONTROLS = [('control', n) for mode, n, _ in PLAN if mode == 'force']
ORDER = [(kind, n) for kind, n, _ in PLAN] + CONTROLS


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binary():
    cmd = ['cargo', 'test', '--release', '--frozen', '--no-default-features', '--lib',
           '--no-run', '--message-format=json']
    build = subprocess.run(cmd, cwd=Q['ROOT'], stdout=subprocess.PIPE, check=True, timeout=180)
    results = [json.loads(line) for line in build.stdout.splitlines()]
    exe, = [Path(r['executable']) for r in results if r.get('executable') and r['profile']['test']]
    return exe.resolve(strict=True)




def fields():
    for i in range(8):
        if i == 1:
            yield 'ple_rows'
        yield f'{i}_attention_input'
        if i in (3, 7):
            yield f'{i}_selected_rows'
        for key in ('attention_output', 'mlp_input', 'experts', 'weights', 'mlp_output', 'residual'):
            yield f'{i}_{key}'
    yield 'hidden'
    yield 'logits'


FIELDS = tuple(fields())


def compare_fields(got, reference, stats):
    if got.keys() != reference.keys() or not set(got).issubset(FIELDS):
        raise ValueError('missing or unexpected observations')
    first, count, maximum = None, 0, 0.
    for key in FIELDS:
        if key not in got:
            continue
        target = reference[key]
        x = np.asarray(got[key])
        if key.endswith('_selected_rows'):
            target = np.sort(target[target >= 0])  # ranking order and padding are not rows
        if target.shape != x.shape:
            raise ValueError(f'{key}: wrong shape {x.shape} vs {target.shape}')
        slot = stats.setdefault(key, dict(max_abs=0., max_rel_nonzero=0., errors=0))
        if key.endswith(('_experts', '_rows')):
            if x.dtype.kind not in 'iu' or target.dtype.kind not in 'iu':
                raise ValueError(f'{key}: integer data required')
            bad = np.flatnonzero(x != target)
        else:
            if target.dtype != np.float32 or x.dtype.kind != 'f':
                raise ValueError(f'{key}: invalid float data')
            x = x.astype(np.float32, copy=False)
            if not np.isfinite(x).all() or not np.isfinite(target).all():
                raise ValueError(f'{key}: nonfinite')
            diff = np.abs(x - target)
            absolute = float(diff.max())
            den = np.abs(target)
            relative = np.divide(diff, den, out=np.zeros_like(diff), where=den != 0)
            slot['max_abs'] = max(slot['max_abs'], absolute)
            slot['max_rel_nonzero'] = max(slot['max_rel_nonzero'], float(relative.max()))
            if key == 'logits':
                maximum = absolute
            bad = np.flatnonzero(diff > 1e-5 + 1e-5 * den)
        if len(bad):
            slot['errors'] += len(bad)
            count += len(bad)
            if first is None:
                i = int(bad[0])
                first = dict(field=key, index=i, actual=x.flat[i].item(), expected=target.flat[i].item())
                if key.endswith('_selected_rows'):
                    first.update(extra=np.setdiff1d(x, target).tolist(),
                                 missing=np.setdiff1d(target, x).tolist())
    return dict(first=first, errors=count, max_abs_logits=maximum)


def validate_end(item, seen):
    mode = item['mode']
    greedy = mode == 'greedy'
    expected = Q['FP32'] if mode == 'control' else Q['LAYOUT']
    if (mode not in ('greedy', 'force', 'control') or item['model'] != MODEL_ID
            or item['layout'] != expected or item['chunk'] != 512 or item['processed'] != 4223
            or item['forwards'] != 135 or len(seen) != 128 or len(item['predictions']) != 128
            or item['forced'] != ([] if greedy else G['fixed'](4224)[4096:])
            or item['tail'] != (None if greedy else 6297)
            or item['generated'] != ([x[1] for x in seen] if greedy else [])
            or any(x in G['STOPS'] for x in item['generated'])
            or item['stop'] != ('length' if greedy else 'replay_complete')):
        raise ValueError(f'invalid {mode} execution summary')
    for i, (obs, pred) in enumerate(zip(seen, item['predictions'], strict=True)):
        if (pred['position'] != 4095 + i or obs != (pred['position'], pred['id'], np.float32(pred['score']))):
            raise ValueError(f'{mode} prediction {i}')


def check_plan(meta, selector):
    seq = G['fixed'](4224)
    if (meta['selector'] != selector or meta['layout'] != Q['LAYOUT'] or meta['codes'] != Q['CODES']
            or meta['cpu_threads'] != 1 or meta['chunk'] != 512 or meta['prompt'] != seq[:4096]
            or meta['forced'] != seq[4096:] or len(meta['rows']) != len(PLAN)):
        raise ValueError('wrong source, selector or execution plan')
    for (kind, n, _), row in zip(PLAN, meta['rows'], strict=True):
        if (row['mode'] != kind or row['n'] != n or not 0 <= row['argmax'] < 248320
                or (kind == 'greedy' and row['argmax'] in G['STOPS']) or not np.isfinite(row['score'])):
            raise ValueError(f'invalid checkpoint {kind} {n}')


def reference(path, selector):
    raw = (path / 'reference.json').read_bytes()
    meta = json.loads(raw)
    check_plan(meta, selector)
    if (meta['modeling'] != '9ff17dd92320b081b148e2352faa71d75ced1ae7f091bd5929bbba84869bc947'
            or meta['scripts'] != {f: sha(HERE / f) for f in ('quant_long.py', 'generate.py', 'quant.py')}
            or meta['files'] != {f: sha(Q['MODEL'] / f) for f in
                                 ('config.json', 'generation_config.json', 'model.safetensors')}):
        raise ValueError('reference source mismatch')
    for row in meta['rows']:
        file = path / f"{row['mode']}-{row['n']}.npz"
        if sha(file) != row['sha256']:
            raise ValueError(f'changed reference: {file.name}')
    return dict(path=path, digest=hashlib.sha256(raw).hexdigest(), meta=meta,
                report=dict(selector=selector, rows=[], fields={}, failed=[]))


def unpack(row):
    trace = row['trace']
    layers = trace['layers']
    scores = np.frombuffer(bytes.fromhex(row['logits']), dtype='<f4')
    if len(layers) != 8 or scores.shape != (248320,) or not np.isfinite(scores).all():
        raise ValueError('invalid Rust trace')
    got = dict(ple_rows=trace['ple_rows'], hidden=trace['hidden'], logits=scores)
    for i, layer in enumerate(layers):
        got.update({f'{i}_{key}': value for key, value in layer.items()})
    if got.keys() != set(FIELDS):
        raise ValueError('wrong trace fields')
    return got


def compare_point(ref, index, got, row_digest):
    kind, n, cold = PLAN[index]
    report, row = ref['report'], ref['meta']['rows'][index]
    path = ref['path'] / f'{kind}-{n}.npz'
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != row['sha256']:
        raise ValueError(f'reference changed during run: {path.name}')
    pred = int(got['logits'].argmax())
    record = dict(mode=kind, n=n, argmax=pred, candidate=row_digest, reference=row['sha256'])
    sides = ['b', 'a'] if cold else ['b']
    failed = False
    with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
        if sorted(arrays.files) != sorted(f'{s}_{k}' for s in sides for k in FIELDS):
            raise ValueError(f'{path.name}: missing or repeated tensors')
        for side in sides:
            target = {key: arrays[f'{side}_{key}'] for key in FIELDS}
            argmax = int(target['logits'].argmax())
            if side == 'b' and (argmax != row['argmax'] or target['logits'][argmax] != np.float32(row['score'])):
                raise ValueError(f'{path.name}: corrupted reference prediction')
            result = compare_fields(got, target, report['fields'])
            result['argmax'] = argmax
            failed |= bool(result['errors']) or pred != argmax
            record[side] = result
    report['rows'].append(record)
    if failed:
        report['failed'].append(f'{kind}-{n}')
    # Never treat subsequent greedy scores as aligned after a different input ID.
    if kind == 'greedy' and pred != row['argmax']:
        raise ValueError(f'greedy diverged after {n}: {pred} vs {row["argmax"]}')
    return failed


def cross_step(stream, got, mode, n, stats):
    # One sequential external scratch file, not 128 resident score vectors.
    routes = np.sort(np.asarray([got[f'{i}_experts'] for i in range(8)]), axis=1)
    logits = got['logits']
    if mode == 'force':
        np.save(stream, routes, allow_pickle=False)
        np.save(stream, logits, allow_pickle=False)
    elif mode == 'control':
        if n == 4096:
            stream.seek(0)
        old_routes = np.load(stream, allow_pickle=False)
        old_logits = np.load(stream, allow_pickle=False)
        stats['rows'] += 1
        stats['route_sets'] += len(routes)
        stats['changed'] += int(np.any(routes != old_routes, axis=1).sum())
        stats['argmax_changes'] += int(logits.argmax() != old_logits.argmax())
        stats['max_abs_logits'] = max(stats['max_abs_logits'], float(abs(logits - old_logits).max()))


def capture(out, references, workstation=None):
    exe = binary() if workstation is None else workstation.resolve(strict=True)
    digest = sha(exe)
    seen = {mode: [] for mode in ('force', 'greedy', 'control')}
    ends, index = {}, 0
    cross = dict(rows=0, route_sets=0, changed=0, argmax_changes=0, max_abs_logits=0.)
    cmd = [str(exe), '--ignored', '--exact', TARGET, '--nocapture']
    if workstation is not None:
        cmd = [str(exe), 'lab', 'y11', 'long']
    with tempfile.TemporaryFile(dir=out) as scratch, subprocess.Popen(
            cmd, cwd=Q['ROOT'], env=dict(os.environ, LF_Y11_LONG='1', CUDA_VISIBLE_DEVICES='-1'), stdout=subprocess.PIPE) as proc:
        timer = threading.Timer(600, proc.kill)
        timer.start()
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                if workstation is not None and not line.startswith((b'LFROW:', b'LFEND:')):
                    raise ValueError('unexpected workstation frame')
                if b'LFEND:' in line:
                    item = json.loads(line.split(b'LFEND:', 1)[1])
                    mode = item['mode']
                    if mode not in seen or mode in ends:
                        raise ValueError('invalid or repeated execution summary')
                    validate_end(item, seen[mode])
                    ends[mode] = item
                    print(mode, 'processed', item['processed'], 'forwards', item['forwards'], flush=True)
                    continue
                if b'LFROW:' not in line:
                    continue
                payload = line.split(b'LFROW:', 1)[1].rstrip()
                row = json.loads(payload)
                mode, n = row['mode'], row['trace']['position'] + 1
                if index >= len(ORDER) or ORDER[index] != (mode, n):
                    raise ValueError(f'unexpected row {mode} {n}')
                got = unpack(row)
                if mode != 'prefix':
                    pred = int(got['logits'].argmax())
                    seen[mode].append((n - 1, pred, got['logits'][pred]))
                if mode != 'control':
                    row_digest = hashlib.sha256(payload).hexdigest()
                    failures = [compare_point(ref, index, got, row_digest) for ref in references]
                    if PLAN[index][2] or any(f and len(r['report']['failed']) == 1
                                             for f, r in zip(failures, references, strict=True)):
                        np.savez(out / f'{mode}-{n}.npz', **got)
                cross_step(scratch, got, mode, n, cross)
                index += 1
            if proc.wait() != 0:
                raise RuntimeError('Rust diagnostics failed')
        finally:
            timer.cancel()
            if proc.poll() is None:
                proc.kill()
        if index != len(ORDER) or ends.keys() != seen.keys() or sha(exe) != digest or scratch.read(1):
            raise ValueError('incomplete Rust run or executable changed')
    cross['changed_fraction'] = cross['changed'] / cross['route_sets']
    identity = 'test_exe' if workstation is None else 'workstation_exe'
    return {identity: digest, 'summaries': ends, 'fp32_vs_q8_forced': cross}


def run(native, stable, target, workstation=None):
    refs = [reference(native, 'native'), reference(stable, 'stable-index-v1')]
    out = G['fresh'](target)
    result = capture(out, refs, workstation)
    result['checker'] = sha(Path(__file__))
    print('FP32 vs Q8 forced', result['fp32_vs_q8_forced'])
    for ref in refs:
        report = ref['report']
        if sha(ref['path'] / 'reference.json') != ref['digest'] or len(report['rows']) != len(PLAN):
            raise ValueError('changed manifest or incomplete comparison')
        report.update(reference=ref['digest'], cases=len(PLAN), passed=len(PLAN) - len(report['failed']))
        result[report['selector']] = report
        print(report['selector'], report['passed'], '/', report['cases'], report['failed'][:8])
    with (out / 'report.json').open('x', encoding='utf-8') as f:
        json.dump(result, f, allow_nan=False, indent=2)
    if any(ref['report']['failed'] for ref in refs):
        raise SystemExit('differences found; see report.json for both selectors')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for arg in ('--native', '--stable', '--out'):
        parser.add_argument(arg, type=Path, required=True)
    parser.add_argument('--workstation', type=Path)
    args = parser.parse_args()
    run(args.native, args.stable, args.out, args.workstation)