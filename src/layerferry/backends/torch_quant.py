"""GGML block decoding using Torch operations on the packed tensor's device.

Q4_K/Q6_K follow gguf-py's FP32 reference arithmetic and block order.
Temporary FP32 decoding is limited to 4096 blocks (~4 MiB of values).
The caller supplies an expert-sized reusable FP16 output workspace.
"""

from __future__ import annotations

import torch

from layerferry.weights.types import QUANT_LAYOUTS, packed_nbytes


_BLOCKS_PER_CHUNK = 4096


def _half_scale(raw: torch.Tensor) -> torch.Tensor:
    return raw.contiguous().view(torch.float16).to(torch.float32)


def _q4_k(blocks: torch.Tensor) -> torch.Tensor:
    count = blocks.shape[0]
    d = _half_scale(blocks[:, :2])
    dmin = _half_scale(blocks[:, 2:4])
    scales = blocks[:, 4:16].reshape(count, 3, 4)
    first, second, packed = scales.unbind(dim=1)
    sc = torch.cat((first & 63, (packed & 15) | ((first >> 2) & 48)), dim=1)
    minimum = torch.cat((second & 63, (packed >> 4) | ((second >> 2) & 48)), dim=1)
    dl = (d * sc.to(torch.float32)).reshape(count, 8, 1)
    ml = (dmin * minimum.to(torch.float32)).reshape(count, 8, 1)
    low = blocks[:, 16:].reshape(count, 4, 32)
    q = torch.stack((low & 15, low >> 4), dim=2).reshape(count, 8, 32).to(torch.float32)
    return (dl * q - ml).reshape(count, 256)


def _q6_k(blocks: torch.Tensor) -> torch.Tensor:
    count = blocks.shape[0]
    scales = blocks[:, 192:208].contiguous().view(torch.int8).to(torch.float32)
    d = _half_scale(blocks[:, 208:210])
    dl = (d * scales).reshape(count, 16, 1)
    low = blocks[:, :128].reshape(count, 2, 64)
    ql = torch.stack((low & 15, low >> 4), dim=2).reshape(count, 8, 32)
    high = blocks[:, 128:192].reshape(count, 2, 32)
    qh = torch.stack(tuple((high >> shift) & 3 for shift in (0, 2, 4, 6)), dim=2)
    qh = qh.reshape(count, 8, 32)
    q = (ql | (qh << 4)).to(torch.int16) - 32
    return (dl * q.reshape(count, 16, 16).to(torch.float32)).reshape(count, 256)


def _q2_0(blocks: torch.Tensor) -> torch.Tensor:
    d = _half_scale(blocks[:, :2])
    shifts = torch.tensor([0, 2, 4, 6], dtype=torch.uint8, device=blocks.device)
    symbols = ((blocks[:, 2:, None] >> shifts) & 3).reshape(-1, 64).to(torch.float32) - 1
    return d * symbols


@torch.no_grad()
def dequantize(data: torch.Tensor, quant_type: str, shape: tuple[int, ...],
               dtype: torch.dtype = torch.float16, out: torch.Tensor | None = None) -> torch.Tensor:
    """Decode one packed projection, preserving device and optional output storage.

    Packed input always contains raw uint8 bytes, including F16/F32. No CPU
    transfer or NumPy decoding occurs; this function is usable on CUDA sm75.
    """
    if quant_type not in {"F16", "F32", "Q4_K", "Q6_K", "Q2_0"}:
        raise ValueError(f"Unsupported GPU expert quantization: {quant_type}")
    expected = packed_nbytes(shape, quant_type)
    if data.dtype != torch.uint8 or not data.is_contiguous() or data.numel() != expected:
        raise ValueError(f"Expected {expected} contiguous uint8 bytes for {quant_type} {shape}")
    if dtype not in (torch.float16, torch.float32, torch.bfloat16):
        raise ValueError("dequantize requires a floating compute dtype")
    if out is None:
        result = torch.empty(shape, device=data.device, dtype=dtype)
    else:
        if tuple(out.shape) != shape or out.device != data.device or out.dtype != dtype or not out.is_contiguous():
            raise ValueError("Output must match shape, device, dtype and be contiguous")
        if out.untyped_storage().data_ptr() == data.untyped_storage().data_ptr():
            raise ValueError("Packed input and dense output must not share storage")
        result = out
    raw = data.reshape(-1)
    destination = result.reshape(-1)
    block_size, type_size = QUANT_LAYOUTS[quant_type]
    finite_checks = []
    if quant_type in ("F16", "F32"):
        scalar_type = torch.float16 if quant_type == "F16" else torch.float32
        values = raw.view(scalar_type)
        chunk_values = _BLOCKS_PER_CHUNK * 256
        for begin in range(0, values.numel(), chunk_values):
            converted = values[begin:begin + chunk_values].to(dtype)
            finite_checks.append(torch.isfinite(converted).all())
            destination[begin:begin + converted.numel()].copy_(converted)
    else:
        blocks = raw.reshape(-1, type_size)
        decode = {"Q4_K": _q4_k, "Q6_K": _q6_k, "Q2_0": _q2_0}[quant_type]
        for begin in range(0, blocks.shape[0], _BLOCKS_PER_CHUNK):
            converted = decode(blocks[begin:begin + _BLOCKS_PER_CHUNK]).to(dtype).reshape(-1)
            finite_checks.append(torch.isfinite(converted).all())
            first = begin * block_size
            destination[first:first + converted.numel()].copy_(converted)
    if not torch.stack(finite_checks).all().item():
        raise ValueError(f"{quant_type}: non-finite or overflowing dequantized weights")
    return result
