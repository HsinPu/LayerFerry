"""Independent FP32 checks for Tiny RAM PLE and four-lane hyper-connections."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
IDS = [7, 0, 42, 248046, 11, 248044, 0, 248319, 9, 42]


def capture():
    result = subprocess.run([
        'cargo', 'test', '--release', '--frozen', '--no-default-features', '--lib',
        'ple_hc_boundaries', '--', '--ignored', '--nocapture'],
        cwd=ROOT, env=dict(os.environ, LF_PLE_HC='1'),
        stdout=subprocess.PIPE, timeout=180, check=True)
    records = [json.loads(line.split(b'LFHC:', 1)[1]) for line in result.stdout.splitlines()
               if b'LFHC:' in line]
    if [item['chunks'] for item in records] != [[10], [9, 1], [3, 3, 4]]:
        raise ValueError('missing or duplicated PLE chunk run')
    for item in records:
        if item['ids'] != IDS or len(item['rows']) != len(IDS):
            raise ValueError('wrong diagnostic sequence')
        if len(item['lanes']) != 4 or not all('ple' in row for row in item['rows']):
            raise ValueError('missing HC or PLE observations')
    return records


def load():
    raw = (ROOT / 'models/Tiny-Qwen4/model.safetensors').read_bytes()
    if hashlib.sha256(raw).hexdigest() != '0a43fc910c88c8761276cb09a8127961a1a621f1e698a890ba714f163e7f436f':
        raise ValueError('wrong Tiny weights')
    start = 8 + int.from_bytes(raw[:8], 'little')
    header = json.loads(raw[8:start])
    def tensor(key, bits=False):
        item = header['model.language_model.' + key]
        lo, hi = item['data_offsets']
        dtype = {'BF16': '<u2', 'I64': '<i8'}[item['dtype']]
        values = np.frombuffer(raw[start+lo:start+hi], dtype=dtype).reshape(item['shape'])
        if bits or dtype == '<i8':
            return values
        return decode(values)
    root = 'layers.1.ple.ple_embedding.'
    shards = [tensor(root + f'ngram_embedding.shard_{i}.weight', True) for i in range(128)]
    table = np.concatenate(shards).ravel()
    if hashlib.sha256(table.tobytes()).hexdigest() != 'bb517bb5ec8c5f07cb098fc6915df0a071901fa69bd9753781692676f6fa9a15':
        raise ValueError('shard order')
    return tensor, table, tensor('embed_tokens.weight')


def decode(bits):
    return (bits.astype('<u4') << 16).view('<f4')


def norm(x, gamma):
    lanes = x.reshape(4, 8)
    return lanes / np.sqrt(np.mean(lanes**2, axis=1, keepdims=True) + 1e-6) * (1 + gamma.reshape(4, 8))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def hc(tensor, root, x):
    n = norm(x, tensor(root + 'hc_norm.weight')).ravel()
    a = tensor(root + 'input_mix_weight_down.weight') @ n / 4
    coeff = sigmoid(tensor(root + 'input_mix_weight_up.weight') @ (a * sigmoid(a)))
    mixed = (coeff*n).reshape(4, 8).mean(axis=0)
    if root == 'hyper_connection_mixer.':
        return mixed, None
    gate = 2 * sigmoid(tensor(root + 'block_inject_weight.weight') @ n / 4)
    return mixed, gate


def ple(tensor, table, x, pos, history, ids=IDS):
    root = 'layers.1.ple.'
    def param(key):
        return tensor(root + key + '.weight')
    def constants(key):
        return tensor(root + 'ple_embedding.' + key).tolist()
    # Reconstruct the prefix from IDs, not the candidate's history.
    prior = []
    for token in reversed(ids[:pos]):
        if token == 248044:
            break
        prior.append(token)
    ids = [ids[pos]] + (prior + [248044, 248044])[:2]
    a, b, c = [(v*m) % (1 << 64) for v, m in zip(ids, constants('layer_multipliers'))]
    sizes = constants('ngram_heads_vocab_sizes')
    rows = [offset + ((a ^ b) if i < 8 else (a ^ b ^ c)) % sizes[i]
            for i, offset in enumerate(constants('ngram_heads_offsets'))]
    bits = table[rows]
    if ids == [42, 0, 7] and hashlib.sha256(bits.tobytes()).hexdigest() != 'd491a55fd6cf8d704fb47e8a6f986722e372c6b0b38817a9bef691b30c6469af':
        raise ValueError('fixed 7,0,42 witness')
    embedding = decode(bits)
    key = norm(param('key_proj') @ embedding, param('norm_key'))
    query = norm(x, param('norm_query'))
    value = param('value_proj') @ embedding
    scores = (key*query).sum(axis=1) / np.sqrt(np.float32(8))
    gates = sigmoid(np.sign(scores) * np.sqrt(np.maximum(abs(scores), 1e-6)))
    gated = np.outer(gates, value)
    u = norm(gated, param('norm_conv')).ravel()
    history.append(u)
    taps = np.stack(history[-10::3])
    z = np.einsum('ij,ji->i', param('conv1d')[:, 0], taps)
    conv = z * sigmoid(z)
    output = x + (gated.ravel() + conv)
    return dict(rows=rows, bits=bits, embedding=embedding, key=key.ravel(), query=query.ravel(),
                value=value, scores=scores, gates=gates, gated=gated.ravel(), input=u,
                history=history[-9:], conv=conv, output=output)


def verify(record, params, maxima):
    tensor, table, embeddings = params
    def check(at, field, got, expected):
        ref = np.asarray(expected)
        val = np.asarray(got)
        label = f'{at} {field}'
        if ref.shape != val.shape or not np.isfinite(ref).all():
            raise ValueError(label + ' shape or reference')
        if field in ('bits', 'rows'):
            ok = val == ref
        else:
            val = val.astype(np.float32)
            ok = np.isclose(val, ref, rtol=1e-5, atol=1e-5)
            maxima[field] = max(maxima.get(field, 0.), float(np.abs(val-ref).max()))
        if not ok.all():
            i = int(np.flatnonzero(~ok)[0])
            raise ValueError(f'{label}[{i}] got {val.flat[i]} expected {ref.flat[i]}')
    history = [np.zeros(32, dtype=np.float32) for _ in range(9)]
    blocks = [f'layers.{i}.{kind}_hyper_connection.' for i in range(8) for kind in ('attn', 'mlp')]
    for pos, row in enumerate(record['rows']):
        at = f'row {pos}'
        if row['position'] != pos or len(row['layers']) != 8:
            raise ValueError(at + ' invalid layer count or position')
        x = np.tile(embeddings[IDS[pos]], 4)
        for i, layer in enumerate(row['layers']):
            if i == 1:
                expected = ple(tensor, table, x, pos, history)
                for field, values in expected.items():
                    got = row['ple_rows'] if field == 'rows' else row['ple'][field]
                    check(at, field, got, values)
                x = expected['output']
            label = f'{at} layer {i}'
            for j, kind in enumerate(('attention', 'mlp')):
                mixed, gate = hc(tensor, blocks[2*i+j], x)
                check(label, kind+'_input', layer[kind+'_input'], mixed)
                # Branch outputs are observed operands. Do not reuse Rust residuals.
                branch = np.asarray(layer[kind+'_output'], dtype=np.float32)
                if branch.shape != (8,) or not np.isfinite(branch).all():
                    raise ValueError(label + ' invalid branch')
                x = x + np.outer(gate, branch).ravel()
            check(label, 'residual', layer['residual'], x)
        check(at, 'hidden', row['hidden'], hc(tensor, 'hyper_connection_mixer.', x)[0])
    y = (np.arange(8, dtype=np.float32) - 3) / 8
    for lane, sample in enumerate(record['lanes']):
        x = np.zeros((4, 8), dtype=np.float32)
        x[lane] = y
        for j, (root, block) in enumerate(zip(blocks, sample['blocks'], strict=True)):
            at = f'lane {lane} block {j}'
            mixed, gate = hc(tensor, root, x)
            check(at, 'mixed', block['mixed'], mixed)
            check(at, 'gate', block['gate'], gate)
            check(at, 'injected', block['injected'], (x + np.outer(gate, y)).ravel())
        check(f'lane {lane}', 'hidden', sample['hidden'], hc(tensor, 'hyper_connection_mixer.', x)[0])


def main():
    records = capture()
    params = load()
    maxima = {}
    for record in records:
        verify(record, params, maxima)
    sample = records[0]
    detected = []
    def fault(obj, key, expected, replace=None):
        old = obj[key]
        obj[key] = old + 1 if replace is None else replace
        try:
            verify(sample, params, {})
        except ValueError as error:
            if expected not in str(error):
                raise
            detected.append(expected)
        else:
            raise AssertionError('missed ' + expected)
        finally:
            obj[key] = old
    # Mutate only the observed copies, never the reference weights or model files.
    _, table, _ = params
    swapped = table.reshape(128, 72).copy()
    swapped[[2, 10]] = swapped[[10, 2]]
    for pos, row in enumerate(sample['rows']):
        wrong_bits = swapped.ravel()[row['ple_rows']].tolist()
        if wrong_bits != row['ple']['bits']:
            fault(row['ple'], 'bits', f'row {pos} bits', wrong_bits)
            break
    else:
        raise AssertionError('no shard swap witness')
    wrong_rows = ple(params[0], table, np.zeros(32, dtype=np.float32), 2,
                     [np.zeros(32, dtype=np.float32) for _ in range(9)],
                     ids=[7, 248044, 42])['rows']
    fault(sample['rows'][2], 'ple_rows', 'row 2 rows', wrong_rows)
    fault(sample['rows'][3]['ple']['history'], 8, 'row 3 history', [0.]*32)
    fault(sample['rows'][9]['ple']['history'][8], 0, 'row 9 history')
    fault(sample['rows'][4]['ple']['gates'], 2, 'row 4 gates')
    fault(sample['rows'][5]['layers'][2]['residual'], 7, 'row 5 layer 2 residual')
    fault(sample['lanes'][3]['blocks'][9]['gate'], 2, 'lane 3 block 9 gate')
    fault(sample['lanes'][1]['hidden'], 0, 'lane 1 hidden')
    print(json.dumps(dict(plans=[x['chunks'] for x in records], rows=len(IDS),
                          lanes=len(sample['lanes']), faults=detected, max_abs=maxima)))


if __name__ == '__main__':
    main()
