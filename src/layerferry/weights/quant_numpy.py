"""CPU decoding for resident weights and on-demand embedding rows."""
from __future__ import annotations
import gguf
import numpy as np
from .types import QUANT_LAYOUTS, packed_nbytes


def dequantize_numpy(raw: np.ndarray, quant_type: str, shape: tuple[int, ...]) -> np.ndarray:
    expected = packed_nbytes(shape, quant_type)
    data = np.asarray(raw)
    if data.dtype != np.uint8 or data.size != expected:
        raise ValueError(f"Expected {expected} uint8 bytes for {quant_type}")
    if quant_type == "Q2_0":
        # GSQ-RCO type 42: fp16 d; 16 bytes of four LSB-first codes,
        # each symbol (code - 1) is one of {-1, 0, +1, +2}.
        blocks = data.reshape(-1, 18)
        scales = blocks[:, :2].copy().view("<f2").astype(np.float32)
        codes = ((blocks[:, 2:, None] >> np.array([0, 2, 4, 6], np.uint8)) & 3)
        decoded = (codes.reshape(-1, 64).astype(np.float32) - 1) * scales
    else:
        block, size = QUANT_LAYOUTS[quant_type]
        byte_shape = (*shape[:-1], shape[-1] // block * size)
        decoded = gguf.quants.dequantize(data.reshape(byte_shape), gguf.GGMLQuantizationType[quant_type])
    result = np.asarray(decoded, dtype=np.float32).reshape(shape)
    if not np.isfinite(result).all():
        raise ValueError(f"{quant_type}: non-finite dequantized weights")
    return result
