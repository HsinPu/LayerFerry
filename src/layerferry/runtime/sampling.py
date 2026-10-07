"""Sampling and incremental text filtering independent of HTTP transport."""
from __future__ import annotations

import torch


def sample_token(logits: torch.Tensor, temperature: float, top_p: float, top_k: int,
                 generator: torch.Generator | None = None) -> int:
    if not torch.isfinite(logits).all().item():
        raise RuntimeError("Cannot sample non-finite logits")
    if temperature == 0:
        return int(logits.argmax().item())
    scores = (logits.float() - logits.float().max()) / temperature
    if not torch.isfinite(scores.max()).item():
        # Subnormal temperatures approach the greedy limit in float32.
        return int(logits.argmax().item())
    if top_k:
        cutoff = torch.topk(scores, min(top_k, scores.numel())).values[-1]
        scores = scores.masked_fill(scores < cutoff, float("-inf"))
    if top_p < 1:
        sorted_scores, indices = torch.sort(scores, descending=True)
        cumulative = F_softmax(sorted_scores).cumsum(0)
        remove = cumulative > top_p
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        scores[indices[remove]] = float("-inf")
    return int(torch.multinomial(F_softmax(scores), 1, generator=generator).item())


def F_softmax(scores: torch.Tensor) -> torch.Tensor:
    return torch.softmax(scores, dim=-1, dtype=torch.float32)


class TextEmitter:
    """Withhold stop prefixes and incomplete UTF-8 pieces until safe to display."""
    def __init__(self, stops: list[str]):
        self.stops = stops
        self.committed = ""
        self.stopped = False

    def update(self, decoded: str, final: bool = False) -> str:
        if not final:
            decoded = decoded.rstrip("\ufffd")
        endpoints = [decoded.find(stop) for stop in self.stops if stop and stop in decoded]
        if endpoints:
            safe = decoded[:min(endpoints)]
            self.stopped = True
        else:
            safe = decoded
            if not final:
                hold = 0
                for stop in self.stops:
                    for length in range(1, min(len(stop), len(safe) + 1)):
                        if safe.endswith(stop[:length]):
                            hold = max(hold, length)
                if hold:
                    safe = safe[:-hold]
        if not safe.startswith(self.committed):
            raise RuntimeError("Tokenizer changed already emitted text")
        delta = safe[len(self.committed):]
        self.committed = safe
        return delta
