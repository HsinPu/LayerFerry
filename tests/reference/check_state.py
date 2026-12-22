"""Replay GDN and QSA state from observed layer inputs, never from prior Rust state."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def capture():
    process = subprocess.run([
        'cargo', 'test', '--release', '--frozen', '--no-default-features', '--lib',
        'state_boundaries', '--', '--ignored', '--nocapture'],
        cwd=ROOT, env=dict(os.environ, LF_STATE_TRACE='1'),
        stdout=subprocess.PIPE, timeout=180, check=True)
    rows = [json.loads(line.split(b'LFSTATE:', 1)[1]) for line in process.stdout.splitlines()
            if b'LFSTATE:' in line]
    if [row['n'] for row in rows] != list(range(1, 40)):
        raise ValueError('expected 39 consecutive committed snapshots')
    return rows


def weights():
    data = (ROOT / 'models/Tiny-Qwen4/model.safetensors').read_bytes()
    if hashlib.sha256(data).hexdigest() != '0a43fc910c88c8761276cb09a8127961a1a621f1e698a890ba714f163e7f436f':
        raise ValueError('wrong weights')
    start = 8 + int.from_bytes(data[:8], 'little')
    layers = [{} for _ in range(8)]
    for name, info in json.loads(data[8:start]).items():
        if not name.startswith('model.language_model.layers.'):
            continue
        _, _, _, index, kind, key = name.split('.', 5)
        if kind not in ('linear_attn', 'self_attn'):
            continue
        lo, hi = info['data_offsets']
        if info['dtype'] != 'BF16':
            raise ValueError(name)
        bits = np.frombuffer(data, '<u2', (hi-lo)//2, start+lo).astype('<u4')
        layers[int(index)][key] = (bits << 16).view('<f4').reshape(info['shape'])
    return layers


def gdn(p, x, past, memory):
    window = np.vstack((past, p['in_proj_qkv.weight'] @ x))
    z = (window.T * p['conv1d.weight'][:, 0]).sum(axis=1)
    features = z / (1 + np.exp(-z))
    k = features[128:256].reshape(4, 32)
    k = np.repeat(k / np.sqrt((k*k).sum(axis=1, keepdims=True) + 1e-6), 2, axis=0)
    v = features[256:].reshape(8, 32)
    u = p['in_proj_a.weight'] @ x + p['dt_bias']
    decay = np.exp(-np.exp(p['A_log']) * np.logaddexp(np.float32(0), u))
    beta = 1 / (1 + np.exp(-(p['in_proj_b.weight'] @ x)))
    before = memory * decay[:, None, None]
    delta = beta[:, None] * (v - np.einsum('hi,hij->hj', k, before))
    return window[1:], before + k[:, :, None] * delta[:, None, :]


def key(raw, gamma, pos):
    y = raw / np.sqrt(np.mean(raw * raw, axis=-1, keepdims=True) + 1e-6) * (1 + gamma)
    phase = np.float32(pos) / np.power(np.float32(1e7), np.arange(8, dtype=np.float32)/8)
    pair = y[..., :8] + 1j * y[..., 8:16]
    rotated = pair * np.exp(1j * phase)
    y[..., :8], y[..., 8:16] = rotated.real, rotated.imag
    return y


def qsa(p, x, n, state):
    raw = (p['k_proj.weight'] @ x).reshape(2, 64)
    state['keys'].append(key(raw, p['k_norm.weight'], n-1))
    state['values'].append(p['v_proj.weight'] @ x)
    state['tail'].append(p['indexer.index_qk_proj.weight'][-128:] @ x)
    state['positions'].append(n-1)
    if n % 4 == 0:
        mean = np.mean(state['tail'], axis=0)
        state['groups'].append(key(mean, p['indexer.k_layernorm.weight'], n-4))
        state['tail'].clear()
        state['positions'].clear()


def verify(rows):
    params = weights()
    history = [(np.zeros((3, 512), np.float32), np.zeros((8, 32, 32), np.float32))
               for _ in range(6)]
    kv = [{k: [] for k in ('keys', 'values', 'tail', 'positions', 'groups')} for _ in range(2)]
    maxima = {}
    for row in rows:
        n = row['n']
        if (len(row['inputs']), len(row['gdn']), len(row['qsa'])) != (8, 6, 2):
            raise ValueError('layer count')
        for layer, p in enumerate(params):
            x = np.asarray(row['inputs'][layer], dtype=np.float32)
            if x.shape != (8,) or not np.isfinite(x).all():
                raise ValueError('invalid attention input')
            if layer % 4 == 3:
                family, slot = 'qsa', layer//4
                qsa(p, x, n, kv[slot])
                expected = kv[slot]
            else:
                family, slot = 'gdn', layer-layer//4
                history[slot] = gdn(p, x, *history[slot])
                expected = dict(zip(('conv', 'memory'), history[slot]))
            for field, values in expected.items():
                label = f'M={n} {family} {slot} {field}'
                ref = np.asarray(values).ravel()
                got = np.asarray(row[family][slot][field])
                if got.shape != ref.shape or not np.isfinite(ref).all():
                    raise ValueError(f'{label} shape or reference')
                if field == 'positions':
                    ok = got == ref
                else:
                    got = got.astype(np.float32)
                    ok = np.isclose(got, ref, rtol=1e-5, atol=1e-5)
                    diff = float(np.max(np.abs(got-ref), initial=0))
                    maxima[field] = max(maxima.get(field, 0.), diff)
                if not ok.all():
                    j = int(np.flatnonzero(~ok)[0])
                    raise ValueError(f'{label}[{j}] got {got[j]} expected {ref[j]}')
    return maxima


def main():
    rows = capture()
    maxima = verify(rows)
    checks = [('gdn', 'memory'), ('gdn', 'conv'), ('qsa', 'tail'),
              ('qsa', 'groups'), ('qsa', 'keys'), ('qsa', 'values'), ('qsa', 'positions')]
    for family, field in checks:
        data = rows[6][family][0][field]
        old = data[0]
        data[0] += 1
        try:
            verify(rows[:7])
        except ValueError as exc:
            if f'M=7 {family} 0 {field}[0]' not in str(exc):
                raise
        else:
            raise AssertionError(f'missed {field} fault')
        finally:
            data[0] = old
    print(json.dumps(dict(rows=len(rows), faults=len(checks), max_abs=maxima)))


if __name__ == '__main__':
    main()
