"""Shared GQA state and normalization algebra; model semantics remain in adapters."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Protocol
import torch

class GenerationState(Protocol):
    length: int

    @property
    def nbytes(self) -> int: ...

    def clear(self) -> None: ...

def rms_norm(value: torch.Tensor, weight: torch.Tensor, epsilon: float) -> torch.Tensor:
    normalized = value.float() * torch.rsqrt(value.float().square().mean(-1, keepdim=True) + epsilon)
    return normalized.to(value.dtype) * weight


def rotate_half(value: torch.Tensor) -> torch.Tensor:
    half = value.shape[-1] // 2
    return torch.cat((-value[..., half:], value[..., :half]), dim=-1)


def apply_rope(query: torch.Tensor, key: torch.Tensor, positions: torch.Tensor,
               base: float) -> tuple[torch.Tensor, torch.Tensor]:
    dim = query.shape[-1]
    inv = base ** (-torch.arange(0, dim, 2, dtype=torch.float32, device=query.device) / dim)
    frequencies = positions.float()[:, None] * inv[None, :]
    angles = torch.cat((frequencies, frequencies), dim=-1)
    cos, sin = angles.cos().to(query.dtype)[None, None, :, :], angles.sin().to(query.dtype)[None, None, :, :]
    return query * cos + rotate_half(query) * sin, key * cos + rotate_half(key) * sin


@dataclass
class KVState:
    keys: list[torch.Tensor | None]
    values: list[torch.Tensor | None]
    length: int = 0

    @classmethod
    def empty(cls, n_layers: int) -> "KVState":
        return cls([None] * n_layers, [None] * n_layers)

    @property
    def nbytes(self) -> int:
        return sum(tensor.numel() * tensor.element_size() for tensor in self.keys + self.values if tensor is not None)


    def clear(self) -> None:
        self.keys.clear()
        self.values.clear()
        self.length = 0
