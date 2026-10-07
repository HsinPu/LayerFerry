"""Bounded FP32 CPU expert arithmetic, with no persistent dense expert cache.

The scratch limit covers arrays owned by this backend, including the returned
output. Packed weights and the caller's hidden tensor are borrowed. Python,
Torch/BLAS internal allocations and allocator overhead need separate host headroom.
"""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock
from typing import Any, Protocol

import numpy as np
import torch
import torch.nn.functional as F

from layerferry.weights.types import PackedExpert, PackedTensor, QUANT_LAYOUTS, packed_nbytes


class Cancellation(Protocol):
    def is_set(self) -> bool: ...


@dataclass(frozen=True)
class _WorkspacePlan:
    batch: int
    hidden: int
    intermediate: int
    rows: int
    width: int
    blocks: int
    nbytes: int


class _DecodeScratch:
    """Explicit ufunc output buffers: no per-tile dense decoding allocation."""

    def __init__(self, blocks: int, finite_values: int) -> None:
        self.finite = np.empty(finite_values, dtype=np.bool_)
        self.d = np.empty((blocks, 1), dtype=np.float32)
        self.dmin = np.empty((blocks, 1), dtype=np.float32)
        self.factors = np.empty((blocks, 16), dtype=np.float32)
        self.low = np.empty((blocks, 256), dtype=np.uint8)
        self.high = np.empty((blocks, 256), dtype=np.uint8)
        self.scales = np.empty((blocks, 8), dtype=np.uint8)
        self.minima = np.empty((blocks, 8), dtype=np.uint8)
        self.temporary = np.empty((blocks, 4), dtype=np.uint8)

    @property
    def nbytes(self) -> int:
        return sum(array.nbytes for array in vars(self).values())

    def check_finite(self, values: np.ndarray, name: str) -> None:
        capacity = self.finite.size
        # A narrow [B,tail_rows] activation view has padding between rows.
        # Flattening it would copy the whole view outside the managed budget.
        vectors = ((values.reshape(-1),) if values.flags.c_contiguous
                   else (row.reshape(-1) for row in values))
        for flat in vectors:
            for start in range(0, flat.size, capacity):
                chunk = flat[start:start + capacity]
                check = self.finite[:chunk.size]
                np.isfinite(chunk, out=check)
                if not check.all():
                    raise ValueError(f"{name}: non-finite CPU reference values")


def _decode_tile(projection: PackedTensor, start: int, rows: int,
                 destination: torch.Tensor, scratch: _DecodeScratch) -> None:
    """Decode contiguous row tiles independently of gguf's NumPy oracle."""
    width = projection.shape[1]
    block_values, block_bytes = QUANT_LAYOUTS[projection.quant_type]
    row_bytes = width // block_values * block_bytes
    raw = projection.data[start * row_bytes:(start + rows) * row_bytes]
    dense = destination.numpy()
    if projection.quant_type in ("F32", "F16"):
        scalar = "<f4" if projection.quant_type == "F32" else "<f2"
        np.copyto(dense, raw.view(scalar).reshape(rows, width), casting="unsafe")
    else:
        blocks = raw.reshape(-1, block_bytes)
        count = blocks.shape[0]
        d = scratch.d[:count]
        np.copyto(d, blocks[:, -2:].view("<f2") if projection.quant_type == "Q6_K"
                  else blocks[:, :2].view("<f2"), casting="unsafe")
        low = scratch.low[:count]
        values = dense.reshape(count, 256)
        factors = scratch.factors[:count]
        if projection.quant_type == "Q4_K":
            dmin = scratch.dmin[:count]
            np.copyto(dmin, blocks[:, 2:4].view("<f2"), casting="unsafe")
            scales, minima = scratch.scales[:count], scratch.minima[:count]
            temp = scratch.temporary[:count]
            first, second, packed = blocks[:, 4:8], blocks[:, 8:12], blocks[:, 12:16]
            np.bitwise_and(first, 63, out=scales[:, :4])
            np.bitwise_and(packed, 15, out=scales[:, 4:])
            np.right_shift(first, 2, out=temp)
            np.bitwise_and(temp, 48, out=temp)
            np.bitwise_or(scales[:, 4:], temp, out=scales[:, 4:])
            np.bitwise_and(second, 63, out=minima[:, :4])
            np.right_shift(packed, 4, out=minima[:, 4:])
            np.right_shift(second, 2, out=temp)
            np.bitwise_and(temp, 48, out=temp)
            np.bitwise_or(minima[:, 4:], temp, out=minima[:, 4:])
            np.copyto(factors[:, :8], scales, casting="unsafe")
            np.copyto(factors[:, 8:], minima, casting="unsafe")
            np.multiply(factors[:, :8], d, out=factors[:, :8])
            np.multiply(factors[:, 8:], dmin, out=factors[:, 8:])
            packed_q = blocks[:, 16:].reshape(count, 4, 32)
            unpacked = low.reshape(count, 4, 2, 32)
            np.bitwise_and(packed_q, 15, out=unpacked[:, :, 0, :])
            np.right_shift(packed_q, 4, out=unpacked[:, :, 1, :])
            np.copyto(values, low, casting="unsafe")
            grouped = values.reshape(count, 8, 32)
            np.multiply(grouped, factors[:, :8, None], out=grouped)
            np.subtract(grouped, factors[:, 8:, None], out=grouped)
        else:
            ql = blocks[:, :128].reshape(count, 2, 64)
            qh = blocks[:, 128:192].reshape(count, 2, 32)
            unpacked = low.reshape(count, 2, 2, 64)
            np.bitwise_and(ql, 15, out=unpacked[:, :, 0, :])
            np.right_shift(ql, 4, out=unpacked[:, :, 1, :])
            high = scratch.high[:count].reshape(count, 2, 4, 32)
            for group, shift in enumerate((0, 2, 4, 6)):
                np.right_shift(qh, shift, out=high[:, :, group, :])
            np.bitwise_and(high, 3, out=high)
            np.left_shift(high, 4, out=high)
            np.bitwise_or(low, high.reshape(count, 256), out=low)
            np.copyto(values, low, casting="unsafe")
            np.subtract(values, np.float32(32), out=values)
            np.copyto(factors, blocks[:, 192:208].view(np.int8), casting="unsafe")
            np.multiply(factors, d, out=factors)
            grouped = values.reshape(count, 16, 16)
            np.multiply(grouped, factors[:, :, None], out=grouped)
    scratch.check_finite(dense, projection.name)


class CPUReferenceBackend:
    """FP32 gate/up/SiLU/down; returned outputs are independently owned.

    One backend accepts one active execute call. It never changes Torch thread
    settings and never caches dequantized projections between calls.
    """

    def __init__(self, scratch_bytes: int, tile_rows: int = 64) -> None:
        if type(scratch_bytes) is not int or scratch_bytes <= 0:
            raise ValueError("CPU reference scratch_bytes must be a positive integer")
        if type(tile_rows) is not int or not 1 <= tile_rows <= 64:
            raise ValueError("CPU reference tile_rows must be between 1 and 64")
        self.scratch_bytes = scratch_bytes
        self.tile_rows = tile_rows
        self.peak_workspace_bytes = 0
        self._execute_lock = Lock()

    @staticmethod
    def _dimensions(expert: PackedExpert) -> tuple[int, int]:
        if not isinstance(expert, PackedExpert):
            raise TypeError("CPU reference requires a PackedExpert")
        for projection in (expert.gate, expert.up, expert.down):
            if not isinstance(projection, PackedTensor) or len(projection.shape) != 2:
                raise ValueError("CPU expert projections must be two-dimensional PackedTensor values")
            expected = packed_nbytes(projection.shape, projection.quant_type)
            data = projection.data
            if (not isinstance(data, np.ndarray) or data.dtype != np.uint8 or data.ndim != 1
                    or not data.flags.c_contiguous or data.nbytes != expected or data.flags.writeable):
                raise ValueError(f"{projection.name}: invalid immutable contiguous packed bytes")
        intermediate, hidden = expert.gate.shape
        if expert.up.shape != (intermediate, hidden) or expert.down.shape != (hidden, intermediate):
            raise ValueError("CPU expert gate/up/down projection shapes do not match")
        return hidden, intermediate

    def _plan(self, expert: PackedExpert, batch: int) -> _WorkspacePlan:
        hidden, intermediate = self._dimensions(expert)
        if type(batch) is not int or batch <= 0:
            raise ValueError("CPU reference batch rows must be a positive integer")
        rows = min(self.tile_rows, max(hidden, intermediate))
        width = max(hidden, intermediate)
        blocks = max((min(rows, projection.shape[0]) * projection.shape[1] // 256
                      for projection in (expert.gate, expert.up, expert.down)
                      if projection.quant_type in ("Q4_K", "Q6_K")), default=0)
        # Output + mid + two activation tiles + one dense tile, all FP32.
        tensor_bytes = 4 * (batch * hidden + batch * intermediate + 2 * batch * rows + rows * width)
        # finite mask + d/dmin/factors + low/high + scale/min/tmp bytes.
        decoding_bytes = rows * width + blocks * (4 + 4 + 64 + 256 + 256 + 8 + 8 + 4)
        return _WorkspacePlan(batch, hidden, intermediate, rows, width, blocks,
                              tensor_bytes + decoding_bytes)

    def required_workspace_bytes(self, expert: PackedExpert, batch_rows: int) -> int:
        """Exact managed buffer bytes, suitable for planning before allocation."""
        return self._plan(expert, batch_rows).nbytes

    @staticmethod
    def _check_cancel(cancel: Cancellation | None) -> None:
        if cancel is not None and cancel.is_set():
            raise InterruptedError("Request cancelled during CPU expert execution")

    @torch.no_grad()
    def execute(self, expert: PackedExpert, hidden: torch.Tensor,
                cancel: Cancellation | None = None) -> torch.Tensor:
        if (not isinstance(hidden, torch.Tensor) or hidden.device.type != "cpu"
                or hidden.dtype != torch.float32 or hidden.ndim != 2
                or not hidden.is_contiguous()):
            raise ValueError("CPU reference hidden must be contiguous CPU float32 [B,H]")
        if cancel is not None and not callable(getattr(cancel, "is_set", None)):
            raise TypeError("CPU reference cancel must provide is_set()")
        if not self._execute_lock.acquire(blocking=False):
            raise RuntimeError("CPU reference backend does not allow concurrent execute calls")
        try:
            self._check_cancel(cancel)
            plan = self._plan(expert, hidden.shape[0])
            if hidden.shape[1] != plan.hidden:
                raise ValueError("CPU reference hidden width does not match expert projections")
            if plan.nbytes > self.scratch_bytes:
                raise ValueError(f"CPU reference needs {plan.nbytes} managed scratch bytes; "
                                 f"budget is {self.scratch_bytes}")
            output = torch.empty((plan.batch, plan.hidden), dtype=torch.float32, device="cpu")
            mid = torch.empty((plan.batch, plan.intermediate), dtype=torch.float32, device="cpu")
            gate = torch.empty((plan.batch, plan.rows), dtype=torch.float32, device="cpu")
            up = torch.empty_like(gate, device="cpu")
            dense = torch.empty(plan.rows * plan.width, dtype=torch.float32, device="cpu")
            scratch = _DecodeScratch(plan.blocks, plan.rows * plan.width)
            allocated = sum(tensor.numel() * tensor.element_size()
                            for tensor in (output, mid, gate, up, dense)) + scratch.nbytes
            assert allocated == plan.nbytes
            self.peak_workspace_bytes = max(self.peak_workspace_bytes, allocated)
            scratch.check_finite(hidden.detach().numpy(), "hidden input")
            for start in range(0, plan.intermediate, plan.rows):
                self._check_cancel(cancel)
                rows = min(plan.rows, plan.intermediate - start)
                weights = dense[:rows * plan.hidden].reshape(rows, plan.hidden)
                gate_tile, up_tile = gate[:, :rows], up[:, :rows]
                _decode_tile(expert.gate, start, rows, weights, scratch)
                torch.mm(hidden, weights.T, out=gate_tile)
                self._check_cancel(cancel)
                _decode_tile(expert.up, start, rows, weights, scratch)
                torch.mm(hidden, weights.T, out=up_tile)
                # Fail before SiLU could conceal a negative overflowing gate.
                scratch.check_finite(gate_tile.numpy(), "gate projection")
                scratch.check_finite(up_tile.numpy(), "up projection")
                F.silu(gate_tile, inplace=True)
                gate_tile.mul_(up_tile)
                scratch.check_finite(gate_tile.numpy(), "expert activation")
                mid[:, start:start + rows].copy_(gate_tile)
            for start in range(0, plan.hidden, plan.rows):
                self._check_cancel(cancel)
                rows = min(plan.rows, plan.hidden - start)
                weights = dense[:rows * plan.intermediate].reshape(rows, plan.intermediate)
                _decode_tile(expert.down, start, rows, weights, scratch)
                result_tile = gate[:, :rows]
                torch.mm(mid, weights.T, out=result_tile)
                scratch.check_finite(result_tile.numpy(), "down projection")
                output[:, start:start + rows].copy_(result_tile)
            self._check_cancel(cancel)
            return output
        finally:
            self._execute_lock.release()

    def about(self) -> dict[str, Any]:
        return {"implementation": "reference_fp32", "math_policy": "fp32_weights_activation_output",
                "supported_quantization_types": list(QUANT_LAYOUTS), "device": "cpu",
                "tile_rows": self.tile_rows, "scratch_bytes": self.scratch_bytes,
                "peak_workspace_bytes": self.peak_workspace_bytes,
                "dense_expert_cache_bytes": 0, "max_inflight_jobs": 1,
                "output_ownership": "independent_per_call",
                "managed_scratch_scope": "output_mid_activation_tiles_dense_tile_decoder_buffers",
                "scratch_excludes": ["borrowed_inputs", "packed_weights", "torch_blas_internal",
                                     "allocator_and_python_overhead"]}
