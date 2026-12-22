"""Y03: observe original ticket rows and reconstruct A's logical state without a cache."""

import runpy
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
Z = runpy.run_path(str(HERE / "check_retention.py"))
R, FIELDS = Z["R"], Z["C"]["FIELDS"]
LINEAR = (0, 1, 2, 4, 5, 6)
INDEXED = (3, 7)
FAULTS = ("clear_layer", "old_id", "zero_position")


def trace(data, n):
    """Only -1 is padding. Reordering selected *rows* never reorders expert slots."""
    result = {k: data[k] for k in FIELDS}
    for i in INDEXED:
        name = f"{i}_selected_rows"
        x = result[name]
        if x.ndim != 1 or x.dtype.kind != "i" or np.any(x < -1) or np.any(x >= n):
            raise ValueError("noncausal selection")
        x = np.sort(x[x >= 0])
        groups, tail = divmod(n, 4)
        count = min(groups, 512) * 4
        if (
            len(x) != count + tail
            or len(np.unique(x)) != len(x)
            or not np.array_equal(x[count:], np.arange(n - tail, n))
            or not np.array_equal(x[:count].reshape(-1, 4) % 4, np.tile(np.arange(4), (count // 4, 1)))
            or not np.all(x[:count:4] + 3 == x[3:count:4])
        ):
            raise ValueError("invalid group or tail")
        result[name] = x
    if result["logits"].shape != (248320,):
        raise ValueError("missing vocabulary")
    return result


def compare(actual, expected, n, *, state=True, stats=None):
    stats = {} if stats is None else stats
    a, b = trace(actual, n), trace(expected, n)
    if state:
        for item, source in ((a, actual), (b, expected)):
            R["state_digest"](source, n)
            item.update({k: source[k] for k in Z["STATE_KEYS"]})
        return Z["compare"](a, b, stats)
    result = Z["C"]["compare_fields"](a, b, stats)
    pred, ref = int(a["logits"].argmax()), int(b["logits"].argmax())
    if pred != ref:
        result["errors"] += 1
        result["first"] = result["first"] or {"field": "argmax", "actual": pred, "expected": ref}
    result.update(argmax=pred, expected_id=ref)
    return result


def history(tensor, length):
    raw = tensor[0, -length:].cpu().numpy()
    return np.pad(raw, ((length - len(raw), 0), (0, 0)))


@contextmanager
def cold_state(model, hf, ids):
    """No DynamicCache. Observe the FP32 tensors before they would be discarded."""
    n = len(ids)
    slots, memory, result = {}, [], {}
    layers = model.model.language_model.layers
    delta, attention = hf.torch_chunk_gated_delta_rule, hf.eager_attention_forward

    def record_delta(*args, **kw):
        if kw["initial_state"] is not None or kw["output_final_state"]:
            raise ValueError("A received history")
        # Pinned fallback computes the terminal matrix even if it discards it before return.
        out, terminal = delta(*args, **dict(kw, output_final_state=True))
        memory.append(terminal[0].cpu().numpy().copy())
        return out, None

    def record_attention(module, q, key, value, *args, **kw):
        for role, tensor in (("keys", key), ("values", value)):
            slots[module.layer_idx, role] = (
                tensor[0].transpose(0, 1).reshape(n, 128).cpu().numpy().copy()
            )
        return attention(module, q, key, value, *args, **kw)

    def hook(slot, extract):
        def inner(module, inputs, output):
            slots[slot] = extract(inputs, output)

        return inner

    with ExitStack() as stack:
        stack.enter_context(patch.object(hf, "torch_chunk_gated_delta_rule", record_delta))
        stack.enter_context(patch.object(hf, "eager_attention_forward", record_attention))

        def watch(layer, slot, fn):
            stack.callback(layer.register_forward_hook(hook(slot, fn)).remove)

        watch(layers[1].ple.norm_conv, "ple", lambda x, y: history(y, 9))
        for i in LINEAR:
            watch(layers[i].linear_attn.in_proj_qkv, (i, "conv"), lambda x, y: history(y, 3))
        for i in INDEXED:
            indexer = layers[i].self_attn.indexer
            watch(indexer.selector, (i, "groups"), lambda x, y: x[1][0, : n // 4].cpu().numpy().copy())
            watch(
                indexer.index_qk_proj,
                (i, "tail"),
                lambda x, y: y[0, n - n % 4 :, -128:].cpu().numpy().copy(),
            )
        yield result
    result.update(
        gdn_memory=np.stack(memory),
        gdn_conv=np.stack([slots[i, "conv"] for i in LINEAR]),
        ple_conv=slots["ple"],
        ple_recent=np.array(([248044] + ids)[-2:][::-1], dtype="<i8"),
        qsa_positions=np.tile(np.arange(n - n % 4, n, dtype="<i8"), (2, 1)),
    )
    for role in ("keys", "values", "groups", "tail"):
        result["qsa_" + role] = np.stack([slots[i, role] for i in INDEXED])
    R["state_digest"](result, n)


class Observer:
    """Single-sequence pinned model. Project only the requested local indices."""

    def __init__(self, stable):
        g = runpy.run_path(str(HERE / "generate.py"))
        self.g, self.t, self.hf = g, g["torch"], g["hf"]
        self.model = g["load"](R["MODEL"])
        self.ids = R["fixed"](4224)
        self.hooks = ExitStack()
        self.rows = {}
        self.stable = stable
        self._observe()

    def close(self):
        self.hooks.close()

    def _observe(self):
        def watch(module, name, fn):
            def capture(mod, x, y):
                self._rows(name, fn(x, y))

            self.hooks.callback(module.register_forward_hook(capture).remove)

        layers = self.model.model.language_model.layers
        for i, layer in enumerate(layers):
            att = layer.self_attn if i in INDEXED else layer.linear_attn
            watch(att, f"{i}_attention_input", lambda x, y: x[0][0])
            watch(att, f"{i}_attention_output", lambda x, y: (y[0] if isinstance(y, tuple) else y)[0])
            watch(layer.mlp, f"{i}_mlp_input", lambda x, y: x[0][0])
            watch(layer.mlp, f"{i}_mlp_output", lambda x, y: y[0])
            watch(layer.mlp.gate, f"{i}_experts", lambda x, y: y[2])
            watch(layer.mlp.gate, f"{i}_weights", lambda x, y: y[1])
            watch(layer, f"{i}_residual", lambda x, y: y[0])
            if i in INDEXED:
                watch(att.indexer, f"{i}_selected_rows", lambda x, y: y[0])
        watch(layers[1].ple.ple_embedding.ngram_embedding, "ple_rows", lambda x, y: x[0][0])
        watch(self.model.model.language_model.hyper_connection_mixer, "hidden", lambda x, y: y[0])

    def _rows(self, name, values):
        if len(values) != self.end - self.start:
            raise ValueError(f"wrong ticket length: {name}")
        for n, row in self.rows.items():
            row[name] = values[n - 1 - self.start].cpu().numpy().copy()

    def cold(self, n):
        with self.t.inference_mode(), cold_state(self.model, self.hf, self.ids[:n]) as state:
            rows, cache = self.step(0, n, None, (n,), cold=True)
        if cache is not None:
            raise ValueError("A produced a cache")
        return dict(rows[n], **state)

    def step(self, start, end, cache, points, *, cold=False, fault=None):
        if (
            not 0 <= start < end <= 4223
            or not points
            or points[-1] != end
            or min(points) <= start
            or list(points) != sorted(set(points))
            or (cold and (start or cache is not None))
            or (not cold and end - start > 512)
            or (cache is None) != (start == 0)
            or (cache is not None and cache.get_seq_length() != start)
            or (fault is not None and (fault not in FAULTS or (start, end) != (3, 4)))
        ):
            raise ValueError("invalid Y03 boundary")
        t = self.t
        self.start, self.end = start, end
        self.rows = {n: {} for n in points}
        ids = self.ids[start:end]
        origin = start
        selector = self.hf.select_topk_indices

        def select(scores, budget, **kw):
            return selector(scores, budget, **dict(kw, deterministic=True))

        with (
            t.inference_mode(),
            patch.object(self.hf, "select_topk_indices", select if self.stable else selector),
        ):
            if fault == "clear_layer":
                cache.get_recurrent_state(0, state_idx=0).zero_()
                cache.get_conv_state(0, state_idx=0).zero_()
            elif fault == "old_id":
                ids = [self.ids[start - 1]]
            elif fault == "zero_position":
                origin = 0
            result = self.model(
                input_ids=t.tensor([ids], dtype=t.int64),
                position_ids=t.arange(origin, origin + len(ids), dtype=t.int64)[None, :],
                attention_mask=t.ones((1, end), dtype=t.int64),
                use_cache=not cold,
                cache=cache,
                logits_to_keep=t.tensor([n - start - 1 for n in points], dtype=t.int64),
            )
            if (
                result.logits.shape != (1, len(points), 248320)
                or not result.logits.isfinite().all()
                or (not cold and (result.cache is None or result.cache.get_seq_length() != end))
                or (cache is not None and result.cache is not cache)
            ):
                raise ValueError("invalid Y03 cache or projection")
            for j, row in enumerate(self.rows.values()):
                row["logits"] = result.logits[0, j].cpu().numpy().copy()
                if set(row) != set(FIELDS):
                    raise ValueError("incomplete row observations")
        return self.rows, result.cache

    def faults(self):
        expected, prior = self.cold(4), self.cold(3)
        events = {}
        for fault in (None, *FAULTS):
            rows, cache = self.step(0, 3, None, (3,))
            if compare(dict(rows[3], **R["state"](cache, 3)), prior, 3)["errors"]:
                raise ValueError("fault baseline mismatch")
            rows, cache = self.step(3, 4, cache, (4,), fault=fault)
            event = compare(dict(rows[4], **R["state"](cache, 4)), expected, 4)
            if bool(event["errors"]) != (fault is not None):
                raise ValueError(f"invalid fault isolation {fault}")
            if fault:
                events[fault] = dict(event, last_good=3, n=4)
        return events
