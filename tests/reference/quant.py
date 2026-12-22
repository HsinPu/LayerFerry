"""Y11: compute the oracle before starting Rust. No model or reference files are modified."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / 'models/Tiny-Qwen4'
CODES = '2c846454d92416e2ee74b4daeabe91311ff12136b5b6671c935df306446bb954'
LAYOUT = '93970b45353bb938341db0f3f373790b6da888dbc80f886c88d9b1c4a5122b1b'
FP32 = '187b93f87f0f385e50ce3fb097314923b8d9cc6f6219a1cce80c0b8c1fa0f0f9'


def source(i):
    return f'model.language_model.layers.{i}.mlp.experts.down_proj'


def oracle():
    raw = (MODEL / 'model.safetensors').read_bytes()
    if hashlib.sha256(raw).hexdigest() != '0a43fc910c88c8761276cb09a8127961a1a621f1e698a890ba714f163e7f436f':
        raise ValueError('wrong source')
    start = 8 + int.from_bytes(raw[:8], 'little')
    header = json.loads(raw[8:start])
    layers = []
    for i in range(8):
        item = header[source(i)]
        if item['dtype'] != 'BF16' or item['shape'] != [32, 8, 128]:
            raise ValueError(source(i))
        a, b = item['data_offsets']
        bf = np.frombuffer(raw[start+a:start+b], '<u2').astype('<u4')
        layers.append((bf << 16).view('<f4').reshape(32, 8, 128))
    x = np.stack(layers).reshape(-1, 32)
    scale = np.max(abs(x), axis=1) / np.float32(127)
    inv = np.divide(1, scale, where=scale!=0, out=np.zeros_like(scale))
    product = x * inv[:, None]
    # Ties away from zero, without adding 0.5 to a value just below a tie.
    frac, whole = np.modf(np.abs(product))
    q = np.copysign(whole + (frac >= .5), product)
    stored = scale.astype('<f2')
    if (not np.isfinite(q).all() or not np.isfinite(stored).all() or np.any(abs(q)>127)
            or np.any((stored == 0) & np.any(x != 0, axis=1))):
        raise ValueError('unrepresentable Q8_0')
    words = np.empty((len(scale), 34), dtype=np.uint8)
    words[:, :2] = stored.view('u1').reshape(-1, 2)
    words[:, 2:] = q.astype('i1').view('u1')
    if hashlib.sha256(words.tobytes()).hexdigest() != CODES:
        raise ValueError('Z08 code digest')
    reals = words[:, :2].copy().view('<f2').astype('<f4') * words[:, 2:].view('i1')
    return words, reals.reshape(8, 32, 8, 128)


def capture():
    result = subprocess.run(['cargo', 'test', '--release', '--frozen', '--no-default-features',
        '--lib', 'y11_mixed_graph', '--', '--ignored', '--nocapture'], cwd=ROOT,
        env=dict(os.environ, LF_Y11='1'), stdout=subprocess.PIPE, check=True, timeout=180)
    blocks = [line.split(b'LFQ8:',1)[1] for line in result.stdout.splitlines() if b'LFQ8:' in line]
    if len(blocks) != 1:
        raise ValueError('missing or repeated Rust Y11 evidence')
    return json.loads(blocks[0])


def install(model, decoded, torch):
    """Only replace the eight down matrices, after verifying the original model."""
    params = dict(model.named_parameters())
    for i, matrix in enumerate(decoded):
        param = params[source(i)]
        if tuple(param.shape) != matrix.shape or param.dtype != torch.float32:
            raise ValueError('wrong down tensor')
        param.copy_(torch.from_numpy(matrix))


def evaluate(decoded):
    ref = runpy.run_path(str(Path(__file__).with_name('generate.py')))
    model = ref['load'](MODEL)
    torch = ref['torch']
    hooks = ref['Capture'](model)
    fixed = [(17*t + 42) % 8192 for t in range(39)]
    prompts = [[42], [7, 0, 42], fixed[:32], fixed]

    def forward(ids):
        hooks.values.clear()
        scores = model(input_ids=torch.tensor([ids], dtype=torch.int64),
                       attention_mask=torch.ones((1, len(ids)), dtype=torch.int64),
                       use_cache=False, logits_to_keep=1).logits[0, -1].cpu().numpy().copy()
        if scores.shape != (248320,) or not np.isfinite(scores).all() or len(hooks.values) != 60:
            raise ValueError('invalid upstream result')
        return scores, dict(hooks.values)

    with torch.inference_mode():
        # Never run the candidate until both FP32 and mixed answers exist.
        baseline = [forward(ids) for ids in prompts]
        install(model, decoded, torch)
        mixed = [forward(ids) for ids in prompts]
        generated = []
        for _ in range(8):
            scores, _ = forward(fixed[:32] + generated)
            generated.append(int(scores.argmax()))
            if generated[-1] in (248044, 248046):
                break
    return prompts, baseline, mixed, generated


def compare_codes(data, words, decoded):
    def exact(blob, ref, name):
        got = np.frombuffer(bytes.fromhex(blob), dtype=ref.dtype)
        if got.size != ref.size:
            raise ValueError(name + ' length')
        diff = np.flatnonzero(got != ref.ravel())
        if len(diff):
            ix = int(diff[0])
            block, slot = divmod(ix, 34 if name == 'code' else 32)
            raise ValueError(f'{name} layer {block//1024} expert {block//32%32} '
                             f'row {block//4%8} block {block%4} slot {slot}')
    exact(data['packed'], words, 'code')
    exact(data['decoded'], decoded, 'decoded')
    if (data['layout'] != LAYOUT or data['fp32'] != FP32
            or data['model'] != '74bfd7f35cdb65070ed6c61a334c56d3e4fc4e198c0ef1f3f853234771e39805'):
        raise ValueError('mixed identity mismatch')
    if data['resident'] != data['fp32_resident'] - decoded.nbytes + words.nbytes:
        raise ValueError('weight budget mismatch')


def compare(data, references):
    prompts, baseline, mixed, generated = references
    maxima = {}
    def check(name, observed, reference, exact=False):
        got = np.asarray(observed)
        if reference.shape != got.shape or not np.isfinite(reference).all() or not np.isfinite(got).all():
            raise ValueError(name+' shape or nonfinite')
        if exact:
            ok = got == reference
        else:
            got = got.astype(np.float32)
            ok = np.isclose(got, reference, rtol=1e-5, atol=1e-5)
            maxima[name] = max(maxima.get(name, 0.), float(abs(got-reference).max()))
        if not ok.all():
            raise ValueError(f'{name} mismatch at {int(np.flatnonzero(~ok)[0])}')
    if data['generated'] != generated:
        raise ValueError('mixed greedy IDs')
    changed = routes = flips = 0
    cross = 0.
    for ids, (base, old), (expected, values), row in zip(prompts, baseline, mixed, data['rows'], strict=True):
        trace = row['trace']
        if (row['ids'] != ids or trace['position'] != len(ids)-1 or len(trace['layers']) != 8
                or len(row['fp32_routes']) != 8):
            raise ValueError('missing row or layer')
        fp = np.frombuffer(bytes.fromhex(row['fp32_logits']), '<f4')
        scores = np.frombuffer(bytes.fromhex(row['logits']), '<f4')
        check('fp32_logits', fp, base)
        check('mixed_logits', scores, expected)
        if scores.argmax() != expected.argmax() or fp.argmax() != base.argmax():
            raise ValueError('same-precision argmax mismatch')
        flips += int(fp.argmax() != scores.argmax())
        cross = max(cross, float(abs(fp-scores).max()))
        for i, layer in enumerate(trace['layers']):
            check('fp32_experts', row['fp32_routes'][i], old[f'{i}_experts'], True)
            for key in ('experts','weights','mlp_input','mlp_output','residual','attention_input','attention_output'):
                check(key, layer[key], values[f'{i}_{key}'], key == 'experts')
            routes += 1
            changed += int(set(layer['experts']) != set(row['fp32_routes'][i]))
        check('hidden', trace['hidden'], values['hidden'])
    return dict(checkpoints=len(prompts), generated=generated, same_precision_max_abs=maxima,
                cross_precision=dict(max_abs_logits=cross, argmax_changes=flips,
                                     route_sets_changed=changed, route_sets=routes))


def main():
    words, decoded = oracle()
    references = evaluate(decoded)
    data = capture()
    compare_codes(data, words, decoded)
    vector = ((np.arange(128, dtype=np.float32) * 17 + 3) % 31 - 15) / 16
    expected = (decoded @ vector).reshape(-1, 8)
    actual = np.asarray(data.get('matvec', []), dtype=np.float32)
    if actual.shape != expected.shape or not np.allclose(actual, expected, atol=1e-5, rtol=1e-5):
        raise ValueError('missing or invalid per-expert down matvec')
    result = compare(data, references)
    result['experts'] = len(actual)
    result['matvec_max_abs'] = float(np.max(np.abs(actual-expected)))
    print(json.dumps(dict(result, blocks=len(words), bytes=words.nbytes, layout=LAYOUT,
                         code_sha256=CODES, resident=data['resident'])))


if __name__ == '__main__':
    main()