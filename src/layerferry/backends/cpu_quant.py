"""Optional packed CPU expert executor using a build-time C ABI DLL.

ctypes.CDLL releases the GIL during native work. It has no Torch C++ or Python
extension ABI dependency. Q8_K activation quantization is part of the explicitly
reported math policy; this is not the FP32 reference backend.
"""
from __future__ import annotations

import ctypes as ct
import hashlib
import json
from pathlib import Path
import sys
from threading import Event, Lock, Thread
from typing import Any

import numpy as np
import torch

from layerferry.weights.types import PackedExpert, PackedTensor, packed_nbytes

_REVISION = "3cf03257f219afbe7334045ff7c6a06ac68c627d"
_NATIVE_DIR = Path(__file__).resolve().parents[3] / "native" / "cpu"
_DLL = _NATIVE_DIR / "build" / "layerferry_cpu.dll"
_TYPES = {"Q4_K": 12, "Q6_K": 14}


class _Projection(ct.Structure):
    _fields_ = [("data", ct.c_void_p), ("bytes", ct.c_uint64),
                ("type", ct.c_int32), ("rows", ct.c_int32), ("cols", ct.c_int32)]


def _load_library() -> tuple[Any, dict]:
    if sys.platform != "win32" or sys.byteorder != "little":
        raise RuntimeError("Native CPU backend currently requires little-endian Windows x86_64")
    if not _DLL.is_file():
        raise RuntimeError("Native CPU backend is not built; run scripts/build_cpu_backend.ps1")
    try:
        metadata = json.loads((_DLL.parent / "build.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError("Native CPU build metadata is missing or invalid") from exc
    if metadata.get("abi") != 1 or metadata.get("ggml_revision") != _REVISION:
        raise RuntimeError("Native CPU build revision or ABI mismatch")
    if metadata.get("dll_sha256") != hashlib.sha256(_DLL.read_bytes()).hexdigest():
        raise RuntimeError("Native CPU DLL checksum mismatch; rebuild it")
    try:
        lib = ct.CDLL(str(_DLL))
    except OSError as exc:
        raise RuntimeError(f"Cannot load native CPU DLL: {exc}") from exc
    signatures = {
        "lf_abi_version": (ct.c_int, []),
        "lf_avx2_available": (ct.c_int, []),
        "lf_workspace_bytes": (ct.c_uint64, [ct.c_int] * 4),
        "lf_create": (ct.c_void_p, [ct.c_int, ct.c_uint64, ct.c_int, ct.c_void_p, ct.c_uint64]),
        "lf_destroy": (None, [ct.c_void_p]),
        "lf_cancel_create": (ct.c_void_p, []),
        "lf_cancel_set": (None, [ct.c_void_p]),
        "lf_cancel_destroy": (None, [ct.c_void_p]),
        "lf_peak_workspace": (ct.c_uint64, [ct.c_void_p]),
        "lf_context_simd": (ct.c_int, [ct.c_void_p]),
        "lf_worker_affinity": (ct.c_int, [ct.c_void_p, ct.c_int, ct.POINTER(ct.c_uint16), ct.POINTER(ct.c_uint64)]),
        "lf_execute": (ct.c_int, [ct.c_void_p, ct.POINTER(_Projection), ct.POINTER(_Projection),
            ct.POINTER(_Projection), ct.c_void_p, ct.c_uint64, ct.c_int, ct.c_void_p,
            ct.c_uint64, ct.c_void_p, ct.c_void_p, ct.c_uint64]),
    }
    for name, (result, args) in signatures.items():
        getattr(lib, name).restype, getattr(lib, name).argtypes = result, args
    if lib.lf_abi_version() != 1:
        raise RuntimeError("Native CPU library ABI mismatch")
    return lib, metadata


def _projection(p: PackedTensor) -> _Projection:
    if not isinstance(p, PackedTensor) or len(p.shape) != 2 or p.quant_type not in _TYPES:
        raise ValueError("Native CPU projection requires Q4_K or Q6_K rank-two packed weights")
    if (p.data.dtype != np.uint8 or p.data.ndim != 1 or not p.data.flags.c_contiguous
            or p.data.flags.writeable or p.data.size != packed_nbytes(p.shape, p.quant_type)):
        raise ValueError("Native CPU weights must be immutable contiguous packed uint8 bytes")
    if any(dim > 1_048_576 for dim in p.shape):
        raise ValueError("Native CPU projection exceeds supported dimensions")
    return _Projection(int(p.data.ctypes.data), p.nbytes, _TYPES[p.quant_type], *p.shape)


class CPUQuantBackend:
    """One serialized expert executor and one persistent bounded native worker pool.

    scratch_bytes includes the returned output, mid, Q8_K buffers and a bounded
    allowance for worker-local state. Caller-owned input/weights, Python object
    overhead, OS thread stacks and native allocator overhead require host headroom.
    Outputs are owned per call and never overwritten by a later execute.
    """

    def __init__(self, scratch_bytes: int, native_threads: int = 8, *, force_scalar: bool = False):
        if type(scratch_bytes) is not int or scratch_bytes < 4096 or scratch_bytes > (1 << 63) - 1:
            raise ValueError("scratch_bytes must be an integer >= 4096")
        if type(native_threads) is not int or not 1 <= native_threads <= 72:
            raise ValueError("native_threads must be in 1..72")
        if type(force_scalar) is not bool:
            raise ValueError("force_scalar must be a bool")
        self.scratch_bytes, self.native_threads = scratch_bytes, native_threads
        self._serial, self._metadata_guard = Lock(), Lock()
        self._context = None
        self._lib, self._build = _load_library()
        error = ct.create_string_buffer(512)
        self._context = self._lib.lf_create(native_threads, scratch_bytes, force_scalar, error, len(error))
        if not self._context:
            raise RuntimeError(error.value.decode("utf-8", errors="replace"))
        self._affinities = []
        for index in range(native_threads):
            group, mask = ct.c_uint16(), ct.c_uint64()
            if self._lib.lf_worker_affinity(self._context, index, ct.byref(group), ct.byref(mask)):
                self._affinities.append({"worker": index, "group": group.value, "mask": hex(mask.value)})
        self._simd = bool(self._lib.lf_context_simd(self._context))
        self._avx2_available = bool(self._lib.lf_avx2_available())
        self._peak = 0

    @classmethod
    def available(cls) -> bool:
        return sys.platform == "win32" and _DLL.is_file()

    @property
    def peak_workspace_bytes(self) -> int:
        with self._metadata_guard:
            if self._context:
                self._peak = int(self._lib.lf_peak_workspace(self._context))
            return self._peak

    def workspace_bytes(self, expert: PackedExpert, batch: int = 1) -> int:
        gate, up, down = (_projection(p) for p in (expert.gate, expert.up, expert.down))
        if (up.rows, up.cols) != (gate.rows, gate.cols) or (down.rows, down.cols) != (gate.cols, gate.rows):
            raise ValueError("Native CPU gate/up/down projection shapes are incompatible")
        if type(batch) is not int or not 1 <= batch <= 4096:
            raise ValueError("Native CPU batch must be in 1..4096")
        required = int(self._lib.lf_workspace_bytes(batch, gate.cols, gate.rows, self.native_threads))
        if not required:
            raise ValueError("Native CPU expert block widths must be divisible by 256")
        return required

    def execute(self, expert: PackedExpert, hidden: torch.Tensor, cancel=None) -> torch.Tensor:
        if (not isinstance(hidden, torch.Tensor) or hidden.device.type != "cpu" or hidden.dtype != torch.float32
                or hidden.ndim != 2 or not hidden.is_contiguous() or hidden.requires_grad):
            raise ValueError("Native CPU input must be contiguous CPU float32 [B,H] without gradients")
        if cancel is not None and not callable(getattr(cancel, "is_set", None)):
            raise TypeError("CPU cancellation token must provide is_set()")
        if not isinstance(expert, PackedExpert):
            raise ValueError("Native CPU execute requires PackedExpert")
        required = self.workspace_bytes(expert, hidden.shape[0])
        if hidden.shape[1] != expert.gate.shape[1]:
            raise ValueError("Native CPU input width does not match expert")
        if required > self.scratch_bytes:
            raise ValueError("Native CPU workspace exceeds scratch budget")
        if cancel is not None and cancel.is_set():
            raise InterruptedError("CPU expert execution cancelled")
        with self._serial:
            if not self._context:
                raise RuntimeError("Native CPU backend is closed")
            projections = [_projection(p) for p in (expert.gate, expert.up, expert.down)]
            result = torch.empty_like(hidden)
            token = self._lib.lf_cancel_create()
            if not token:
                raise MemoryError("Cannot allocate native CPU cancellation token")
            finished = None
            monitor = None
            monitor_started = False
            try:
                # Every allocation after obtaining the native token belongs to this
                # finally scope, including cancellation monitor setup failures.
                finished = Event()
                if cancel is not None:
                    def check_cancel() -> None:
                        while not finished.wait(0.01):
                            if cancel.is_set():
                                self._lib.lf_cancel_set(token)
                                return
                    monitor = Thread(target=check_cancel, name="LayerFerry CPU cancel", daemon=True)
                    monitor.start()
                    monitor_started = True
                    if cancel.is_set():
                        self._lib.lf_cancel_set(token)
                error = ct.create_string_buffer(512)
                # CDLL releases the GIL. Owners and the result stay alive until all native workers join.
                status = self._lib.lf_execute(self._context, *(ct.byref(p) for p in projections),
                    hidden.data_ptr(), hidden.numel(), hidden.shape[0], result.data_ptr(), result.numel(),
                    token, error, len(error))
                if status == 2 or (cancel is not None and cancel.is_set()):
                    raise InterruptedError("CPU expert execution cancelled")
                if status:
                    raise ValueError(error.value.decode("utf-8", errors="replace"))
                return result
            finally:
                try:
                    if finished is not None:
                        finished.set()
                    if monitor_started:
                        monitor.join()
                finally:
                    self._lib.lf_cancel_destroy(token)

    def about(self) -> dict:
        return {"backend": "ggml_quant", "math_policy": "q8_k_activations_fp32_intermediate",
            "quant_types": list(_TYPES), "ggml_revision": _REVISION,
            "compiler": self._build["compiler"], "toolchain": "ziglang 0.14.1",
            "binding": "C ABI DLL via ctypes.CDLL (GIL released)", "abi": 1,
            "isa": "avx2+fma+f16c" if self._simd else "baseline",
            "avx2_os_state_available": self._avx2_available,
            "native_threads": self.native_threads, "placement": "system",
            "worker_affinities": self._affinities,
            "scratch_bytes": self.scratch_bytes, "peak_workspace_bytes": self.peak_workspace_bytes,
            "persistent_dense_expert_bytes": 0}

    def close(self) -> None:
        with self._serial, self._metadata_guard:
            if self._context:
                self._peak = int(self._lib.lf_peak_workspace(self._context))
                self._lib.lf_destroy(self._context)
                self._context = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        if getattr(self, "_context", None):
            try:
                self.close()
            except Exception:
                pass
