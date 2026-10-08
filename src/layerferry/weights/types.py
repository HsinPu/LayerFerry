"""Immutable, byte-accurate weight descriptions; shapes use Torch row order."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from math import prod
from typing import Any

import numpy as np


# Number of values and bytes in one GGML block, including scales/minima.
QUANT_LAYOUTS: dict[str, tuple[int, int]] = {
    "F32": (1, 4), "F16": (1, 2), "BF16": (1, 2),
    "Q2_0": (64, 18), "Q4_0": (32, 18), "Q5_0": (32, 22), "Q8_0": (32, 34),
    "Q3_K": (256, 110), "Q4_K": (256, 144), "Q5_K": (256, 176), "Q6_K": (256, 210),
    "IQ4_NL": (32, 18), "IQ4_XS": (256, 136),
}


def packed_nbytes(shape: tuple[int, ...], quant_type: str) -> int:
    if not shape or any(type(dim) is not int or dim <= 0 for dim in shape):
        raise ValueError(f"Invalid tensor shape: {shape!r}")
    if quant_type not in QUANT_LAYOUTS:
        raise ValueError(f"Unsupported GGML tensor type: {quant_type}")
    block_size, type_size = QUANT_LAYOUTS[quant_type]
    if shape[-1] % block_size:
        raise ValueError(f"{quant_type} row width {shape[-1]} is not divisible by {block_size}")
    return prod(shape) // block_size * type_size


@dataclass(frozen=True, eq=False)
class PackedTensor:
    name: str
    shape: tuple[int, ...]
    quant_type: str
    data: np.ndarray

    def __post_init__(self) -> None:
        expected = packed_nbytes(self.shape, self.quant_type)
        if self.data.dtype != np.uint8:
            raise ValueError("PackedTensor.data must contain raw uint8 bytes")
        if self.data.size != expected:
            raise ValueError(f"{self.name}: expected {expected} packed bytes, got {self.data.size}")
        # Own each projection, including each expert slice: never retain a mmap view.
        owned = np.array(self.data.reshape(-1), dtype=np.uint8, copy=True, order="C")
        owned.setflags(write=False)
        object.__setattr__(self, "data", owned)

    @property
    def nbytes(self) -> int:
        return int(self.data.nbytes)


@dataclass(frozen=True)
class PackedExpert:
    layer: int
    expert_id: int
    gate: PackedTensor
    up: PackedTensor
    down: PackedTensor

    @property
    def nbytes(self) -> int:
        return self.gate.nbytes + self.up.nbytes + self.down.nbytes


@dataclass(frozen=True)
class ModelManifest:
    architecture: str
    n_layers: int
    n_experts: int
    n_experts_used: int
    n_embd: int
    n_ff: int
    n_heads: int
    n_kv_heads: int
    n_ctx: int
    rope_base: float
    rms_eps: float
    vocab_size: int
    eos_ids: tuple[int, ...]
    quantization_types: tuple[str, ...]
    sha256: str
    file_size: int
    revision: str | None = None
    source_repo: str | None = None
    gguf_version: int = 3
    endian: str = "little"
    layout_version: int = 1
    tensors: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    head_dim: int | None = None
    norm_topk_prob: bool = False
    architecture_params: dict[str, Any] = field(default_factory=dict)
    shards: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    schema_version: int = 2

    def __post_init__(self) -> None:
        if self.head_dim is None:
            if self.architecture != "olmoe" or self.n_embd % self.n_heads:
                raise ValueError("This model requires an explicit attention head dimension")
            object.__setattr__(self, "head_dim", self.n_embd // self.n_heads)
        if type(self.head_dim) is not int or self.head_dim < 2 or self.head_dim % 2:
            raise ValueError("Attention head dimension must be a positive even integer")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
