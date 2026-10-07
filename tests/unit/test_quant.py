"""Block arithmetic is checked against the independent official NumPy oracle."""

import gguf
import numpy as np
import pytest
import torch

from layerferry.backends import torch_quant
from layerferry.backends.torch_quant import dequantize


DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is unavailable"))]


def random_blocks(quant_type, count=11):
    rng = np.random.default_rng(1024)
    size = {"Q4_K": 144, "Q6_K": 210}[quant_type]
    blocks = rng.integers(0, 256, (count, size), dtype=np.uint8)
    if quant_type == "Q4_K":
        blocks[:, :4] = rng.uniform(-0.4, 0.4, (count, 2)).astype(np.float16).view(np.uint8)
    else:
        blocks[:, 208:] = rng.uniform(-0.02, 0.02, (count, 1)).astype(np.float16).view(np.uint8)
    return blocks


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("quant_type", ["Q4_K", "Q6_K"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_random_blocks_match_official_oracle(quant_type, dtype, device):
    blocks = random_blocks(quant_type)
    expected = gguf.quants.dequantize(blocks, gguf.GGMLQuantizationType[quant_type])
    actual = dequantize(torch.from_numpy(blocks).to(device), quant_type, (11, 256), dtype)
    assert actual.device.type == device
    torch.testing.assert_close(actual.cpu(), torch.from_numpy(expected).to(dtype), rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_q4_nibble_order_and_minimum(device):
    block = np.zeros((1, 144), dtype=np.uint8)
    block[:, :4] = np.array([[1.0, 0.5]], dtype=np.float16).view(np.uint8)
    # All eight scales=1, minima=2, including packed scales 4..7.
    block[:, 4:8] = 1
    block[:, 8:12] = 2
    block[:, 12:16] = 0x21
    block[:, 16:] = np.arange(128, dtype=np.uint8)
    expected = np.concatenate([
        values for group in range(4)
        for values in ((np.arange(group * 32, (group + 1) * 32) & 15) - 1,
                       (np.arange(group * 32, (group + 1) * 32) >> 4) - 1)
    ]).astype(np.float32)
    actual = dequantize(torch.from_numpy(block).to(device), "Q4_K", (1, 256), torch.float32)
    np.testing.assert_array_equal(actual.cpu().numpy().ravel(), expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("packed_value,quantized", [(0, -32), (255, 31)])
def test_q6_signed_scales_and_zero_point(device, packed_value, quantized):
    block = np.full((1, 210), packed_value, dtype=np.uint8)
    scales = np.array([-128, -127, -8, -1, 0, 1, 8, 127] * 2, dtype=np.int8)
    block[:, 192:208] = scales.view(np.uint8)
    block[:, 208:] = np.array([[0.25]], dtype=np.float16).view(np.uint8)
    expected = np.repeat(scales.astype(np.float32) * 0.25 * quantized, 16)
    actual = dequantize(torch.from_numpy(block).to(device), "Q6_K", (1, 256), torch.float32)
    np.testing.assert_array_equal(actual.cpu().numpy().ravel(), expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("quant_type,source_dtype", [("F16", np.float16), ("F32", np.float32)])
def test_float_bytes_and_reusable_workspace(device, quant_type, source_dtype):
    values = np.array([[-3.125, 0, 1.5], [2, -7.75, 4.25]], dtype=source_dtype)
    raw = torch.from_numpy(values.view(np.uint8).reshape(-1).copy()).to(device)
    workspace = torch.empty(values.shape, dtype=torch.float32, device=device)
    result = dequantize(raw, quant_type, values.shape, torch.float32, out=workspace)
    assert result is workspace
    np.testing.assert_array_equal(result.cpu().numpy(), values.astype(np.float32))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("quant_type", ["Q4_K", "Q6_K"])
def test_chunk_boundaries_and_reused_output(monkeypatch, device, quant_type):
    monkeypatch.setattr(torch_quant, "_BLOCKS_PER_CHUNK", 3)
    blocks = random_blocks(quant_type, 10)
    expected = gguf.quants.dequantize(blocks, gguf.GGMLQuantizationType[quant_type]).reshape(5, 512)
    workspace = torch.empty((5, 512), device=device, dtype=torch.float32)
    result = dequantize(torch.from_numpy(blocks).to(device), quant_type, (5, 512), torch.float32, workspace)
    assert result.data_ptr() == workspace.data_ptr()
    np.testing.assert_array_equal(result.cpu().numpy(), expected)


def test_validation_and_nonfinite_output():
    with pytest.raises(ValueError, match="Unsupported"):
        dequantize(torch.zeros(128, dtype=torch.uint8), "Q8_0", (256,))
    with pytest.raises(ValueError, match="row width"):
        dequantize(torch.zeros(144, dtype=torch.uint8), "Q4_K", (255,))
    with pytest.raises(ValueError, match="contiguous uint8"):
        dequantize(torch.zeros(145, dtype=torch.uint8), "Q4_K", (256,))
    with pytest.raises(ValueError, match="Output must match"):
        dequantize(torch.zeros(144, dtype=torch.uint8), "Q4_K", (256,), out=torch.zeros(255))
    raw = torch.zeros(12, dtype=torch.uint8)
    with pytest.raises(ValueError, match="share storage"):
        dequantize(raw, "F16", (6,), out=raw.view(torch.float16))
    for value in (np.nan, np.inf, 1e9):
        raw = torch.from_numpy(np.array([value], dtype=np.float32).view(np.uint8))
        with pytest.raises(ValueError, match="non-finite or overflowing"):
            dequantize(raw, "F32", (1,))
