"""Replay the Tiny MoE operator only, from observed inputs and pinned BF16 bytes."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np


WEIGHTS = "0a43fc910c88c8761276cb09a8127961a1a621f1e698a890ba714f163e7f436f"


def load(model):
    raw = (model / 'model.safetensors').read_bytes()
    if hashlib.sha256(raw).hexdigest() != WEIGHTS:
        raise ValueError('unexpected Tiny weights')
    start = 8 + int.from_bytes(raw[:8], 'little')
    header = json.loads(raw[8:start])
    layers = []
    for i in range(8):
        prefix = f'model.language_model.layers.{i}.mlp.'
        tensors = {}
        for name, item in header.items():
            if not name.startswith(prefix):
                continue
            if item['dtype'] != 'BF16':
                raise ValueError(name)
            lo, hi = item['data_offsets']
            bits = np.frombuffer(raw, '<u2', (hi-lo)//2, start+lo).astype('<u4')
            tensors[name[len(prefix):]] = (bits << 16).view('<f4').reshape(item['shape'])
        layers.append(tensors)
    return layers


def capture(exe, model, ids):
    output = subprocess.check_output([
        str(exe.resolve(strict=True)), 'tiny', 'infer', '--model-dir', str(model.resolve()),
        '--ids', ','.join(map(str, ids)), '--max-new-tokens', '0', '--trace'], timeout=180)
    result = json.loads(output)
    if (result['backend'] != 'rust-cpu-fp32' or result['processed'] != len(ids)
            or result['trace']['position'] != len(ids)-1 or result['generated_ids']):
        raise ValueError('unexpected inference path')
    return result['trace']['layers']


def reference(p, x):
    # Matrix products on all selected experts at once; no Rust or Transformers ops.
    scores = p['gate.weight'] @ x
    probs = np.exp(scores - scores.max())
    probs /= probs.sum()
    ids = np.argsort(-probs, kind='stable')[:8]
    weights = probs[ids] / probs[ids].sum()
    gate, up = np.split(p['experts.gate_up_proj'][ids] @ x, 2, axis=-1)
    hidden = gate / (1 + np.exp(-gate)) * up
    routed = np.einsum('i,ijk,ik->j', weights, p['experts.down_proj'][ids], hidden)
    gate = p['shared_expert.gate_proj.weight'] @ x
    up = p['shared_expert.up_proj.weight'] @ x
    shared = p['shared_expert.down_proj.weight'] @ (gate / (1 + np.exp(-gate)) * up)
    out = routed + shared / (1 + np.exp(-(p['shared_expert_gate.weight'] @ x)))
    return {'experts': ids, 'weights': weights, 'mlp_output': out}


def check(params, layers):
    if len(layers) != 8 or len(params) != 8:
        raise ValueError('layer count')
    maxima = {'weights': 0., 'mlp_output': 0.}
    for i, (p, layer) in enumerate(zip(params, layers)):
        x = np.asarray(layer['mlp_input'], dtype=np.float32)
        if x.shape != (8,) or not np.isfinite(x).all():
            raise ValueError(f'layer {i} input')
        for key, expected in reference(p, x).items():
            got = np.asarray(layer[key])
            if got.shape != expected.shape or not np.isfinite(expected).all():
                raise ValueError(f'layer {i} {key} shape or nonfinite reference')
            if key == 'experts':
                ok = got == expected
            else:
                got = got.astype(np.float32)
                # This local probe is stricter for tiny MLP outputs; the end-to-end
                # reference comparator retains its original tolerance.
                atol = 1e-8 if key == 'mlp_output' else 1e-7
                ok = np.isclose(got, expected, atol=atol, rtol=1e-5)
                maxima[key] = max(maxima[key], float(np.abs(got-expected).max()))
            if not ok.all():
                j = int(np.flatnonzero(~ok)[0])
                raise ValueError(f'layer {i} {key}[{j}] got {got[j]} expected {expected[j]}')
    return maxima


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--exe', required=True, type=Path)
    args = parser.parse_args()
    params = load(args.model)
    digest = hashlib.sha256(args.exe.read_bytes()).hexdigest()
    rows = []
    for n in range(1, 40):
        ids = [(17*t+42) % 8192 for t in range(n)]
        try:
            rows.append(check(params, capture(args.exe, args.model, ids)))
        except ValueError as error:
            raise ValueError(f'row {n-1}: {error}') from error
    if hashlib.sha256(args.exe.read_bytes()).hexdigest() != digest:
        raise RuntimeError('executable changed')
    print(json.dumps(dict(exe=digest, weights_sha256=WEIGHTS, rows=len(rows),
                          layers=len(rows)*len(params), numpy=np.__version__,
                          max_abs={k: max(row[k] for row in rows) for k in rows[0]})))
