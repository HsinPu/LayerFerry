"""lf-p1-v1: standalone synthetic reference, no CSV or candidate reads."""

import hashlib
from copy import deepcopy
from functools import lru_cache

import numpy as np

IDS = (1, 5, 0, 7, 13, 2, 10, 1, 0, 9, 6, 2, 7)
FAULTS = {
    "joint_rms": (0, 0),
    "reverse_conv": (0, 0),
    "div_heads": (0, 0),
    "swap_scales": (0, 0),
    "ignore_zero": (3, 1),
    "late_relu": (11, 3),
}


@lru_cache(maxsize=256)
def weight(name, r, c, dtype):
    def element(i):
        raw = hashlib.sha256(f"lf-p1-v1/{name}/{i}".encode("ascii")).digest()
        return (int.from_bytes(raw[:2], "little") - 32768) / 65536

    w = np.fromiter((element(i) for i in range(r * c)), dtype=dtype).reshape(r, c)
    w.flags.writeable = False
    return w


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def silu(x):
    return x * sigmoid(x)


def norm(x, l2=False):
    reduce = np.sum if l2 else np.mean
    return x / np.sqrt(reduce(x * x, axis=-1, keepdims=True) + 1e-6)


def softmax(x):
    exp = np.exp(x - x.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def rotate(x, pos):
    theta = np.array([pos, pos / 100], dtype=x.dtype)
    c, s = np.cos(theta), np.sin(theta)
    a, b = x[..., :2], x[..., 2:]
    return np.concatenate([a * c - b * s, a * s + b * c], axis=-1)


class Sequence:
    def __init__(self, dtype, variant, fault):
        self.dtype = dtype
        self.variant = variant
        self.fault = fault
        self.tokens = []
        self.history = {}
        self.s = np.zeros((3, 4, 2, 2), dtype)
        self.keys = []
        self.values = []
        self.raw = []

    def w(self, name, r, c):
        return weight(name, r, c, self.dtype)

    def mv(self, name, r, x):
        w = self.w(name, r, x.size)
        if self.variant == "reduce":
            return (w * x.ravel()).sum(axis=1)
        return w @ x.ravel()

    def m(self, name, r, x):
        return self.mv(f"{self.layer}/{name}", r, x)

    def conv(self, name, v, dilation):
        key = f"{self.layer}/{name}"
        history = self.history.setdefault(key, np.zeros((3 * dilation, len(v)), self.dtype))
        taps = np.vstack((history[::dilation], v))
        w = self.w(key, 4, len(v))
        self.history[key] = np.vstack((history[1:], v))
        if self.fault == "reverse_conv":
            w = w[::-1]
        return silu((taps * w).sum(axis=0))

    def mix(self, x, name):
        u = norm(x.ravel() if self.fault == "joint_rms" else x).ravel()
        z = self.mv(name + "D", 8, u) / 4
        return (u * sigmoid(self.mv(name + "U", 32, silu(z[:4])))).reshape(4, 8).mean(
            axis=0
        ), 2 * sigmoid(z[4:])

    def ple(self, x, token, row):
        b, a = ([0, 0] + self.tokens)[-2:]
        if a == 0 and self.fault != "ignore_zero":
            b = 0
        u = (3 * token) ^ (5 * a)
        idx = np.array([u % 11, 11 + (u ^ (7 * b)) % 13])
        row["ple"] = idx
        e = self.w("tab", 24, 4)[idx].ravel()
        k = self.m("pk", 32, e).reshape(4, 8)
        scores = (norm(x) * norm(k)).sum(axis=1) / self.dtype(8) ** self.dtype(0.5)
        v = sigmoid(np.sign(scores) * np.sqrt(np.maximum(abs(scores), 1e-6)))[:, None] * self.m(
            "pv", 8, e
        )
        conv = self.conv("pc", norm(v).ravel(), 3)
        row["ple_history"] = self.history["1/pc"]
        row["ple_value"] = v
        return x + v + conv.reshape(4, 8)

    def gdn(self, y, row):
        features = self.conv("gc", self.m("g", 16, y), 1)
        q = norm(features[:4].reshape(2, 2), True)
        k = norm(features[4:8].reshape(2, 2), True)
        v = features[8:].reshape(4, 2)
        beta = sigmoid(self.m("beta", 4, y))
        d = np.exp(-np.logaddexp(self.dtype(0), self.m("alpha", 4, y)))
        heads = []
        for h in range(4):
            i = h // 2 if self.fault == "div_heads" else h % 2
            a = d[h] * self.s[self.layer, h]
            state = a + np.outer(k[i], beta[h] * (v[h] - k[i] @ a))
            self.s[self.layer, h] = state
            heads.append(norm(q[i] @ state / np.sqrt(self.dtype(2))))
        row["state"] = self.s[self.layer].copy()
        row["gdn_history"] = self.history[f"{self.layer}/gc"]
        return np.concatenate(heads)

    def qsa(self, y, row):
        pos = len(self.tokens)
        q = rotate(norm(self.m("q", 8, y).reshape(2, 4)), pos)
        iq = rotate(norm(self.m("iq", 8, y).reshape(2, 4)), pos)
        self.keys.append(rotate(norm(self.m("k", 4, y)), pos))
        self.values.append(self.m("v", 4, y))
        self.raw.append(self.m("ik", 4, y))
        scores = []
        n = len(self.raw) // 4
        for j in range(n):
            pooled = rotate(norm(np.mean(self.raw[4 * j : 4 * j + 4], axis=0)), 4 * j)
            dots = iq @ pooled
            scores.append(
                np.maximum(dots.sum(), 0) / 2
                if self.fault == "late_relu"
                else np.maximum(dots, 0).sum() / 2
            )
        chosen = sorted(sorted(range(n), key=lambda j: (-scores[j], j))[:2])
        visible = [4 * j + i for j in chosen for i in range(4)] + list(range(n * 4, pos + 1))
        row.update(
            blocks=np.asarray(chosen, dtype=np.int64),
            visible=np.array(visible),
            keys=np.stack(self.keys),
            values=np.stack(self.values),
            raw=np.stack(self.raw),
            scores=np.asarray(scores, dtype=self.dtype),
        )
        probs = softmax(q @ row["keys"][visible].T / 2)
        row["attention"] = probs
        return (probs @ row["values"][visible]).ravel()

    def ffn(self, y, row):
        prob = softmax(self.m("r", 4, y))
        ids = np.argsort(-prob, kind="stable")[:2]
        scales = prob[ids] / prob[ids].sum()
        if self.fault == "swap_scales":
            scales = scales[::-1]

        def expert(t):
            return self.m(t + "d", 8, silu(self.m(t + "g", 4, y)) * self.m(t + "u", 4, y))

        routed = np.stack([expert(f"e{i}") for i in ids])
        shared = sigmoid(self.m("sg", 1, y)) * expert("es")
        row.update(experts=ids, scales=scales, router=prob, routed=routed, shared=shared)
        return scales[0] * routed[0] + scales[1] * routed[1] + shared

    def step(self, token):
        x = np.tile(self.w("emb", 16, 8)[token], (4, 1))
        rows = []
        for layer in range(4):
            self.layer = layer
            row = {
                "coordinate": np.array([len(self.tokens), layer]),
                "prefix": np.array([*self.tokens, token]),
                "ple": np.array([-1, -1]),
                "blocks": np.empty(0, np.int64),
            }
            if layer == 1:
                x = self.ple(x, token, row)
            y, j = self.mix(x, f"{layer}/a")
            row.update(a_mix=y, a_gate=j)
            out = self.gdn(y, row) if layer < 3 else self.qsa(y, row)
            x = x + j[:, None] * self.m("o", 8, out * sigmoid(self.m("z", 8, y)))
            y, j = self.mix(x, f"{layer}/f")
            row.update(after_attention=x, f_mix=y, f_gate=j)
            x = x + j[:, None] * self.ffn(y, row)
            row["residual"] = x
            if layer == 3:
                head, _ = self.mix(x, "head")
                logits = self.mv("out", 16, head)
                row.update(head=head, logits=logits, greedy=np.asarray(logits.argmax()))
            rows.append(row)
        self.tokens.append(token)
        return rows


def run(plan, *, dtype=np.float32, variant="matvec", fault=None, retry=None):
    if not plan or any(type(n) is not int or n < 1 for n in plan) or sum(plan) != len(IDS):
        raise ValueError("invalid P1 plan")
    if (
        variant not in ("matvec", "reduce")
        or fault is not None
        and fault not in FAULTS
        or retry not in (None, 3, 8, 12)
    ):
        raise ValueError("invalid mode")
    state = Sequence(dtype, variant, fault)
    rows = []
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for count in plan:
            pending = deepcopy(state)
            part = []
            for pos in range(len(state.tokens), len(state.tokens) + count):
                if pos == retry:
                    abandoned = deepcopy(pending)
                    abandoned.step(IDS[pos])
                    if len(abandoned.tokens) != pos + 1 or len(pending.tokens) != pos:
                        raise ValueError("rollback failed")
                part.extend(pending.step(IDS[pos]))
            rows.extend(part)
            state = pending
    return rows
