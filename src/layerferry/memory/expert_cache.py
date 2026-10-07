"""Bounded packed GPU experts. CUDA events protect slots and staging buffers."""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np
import torch

from layerferry.weights.types import PackedExpert


@dataclass
class Slot:
    data: torch.Tensor
    key: tuple[int, int] | None = None
    last_used: int = 0
    leases: int = 0
    ready: Any = None
    done: Any = None


class ExpertLease:
    def __init__(self, cache: "ExpertCache", slot: Slot, expert: PackedExpert):
        self.cache, self.slot, self.expert = cache, slot, expert
        self.released = False

    def projection(self, name: str) -> torch.Tensor:
        if self.released:
            raise RuntimeError("Cannot read a released expert lease")
        offset = 0
        for key in ("gate", "up", "down"):
            packed = getattr(self.expert, key)
            if key == name:
                return self.slot.data[offset:offset + packed.nbytes]
            offset += packed.nbytes
        raise KeyError(name)

    def release(self) -> None:
        if self.released:
            return
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(self.cache.device))
        self.slot.done = event
        self.slot.leases -= 1
        self.released = True

    def __enter__(self) -> "ExpertLease":
        return self

    def __exit__(self, *_: Any) -> None:
        self.release()


class ExpertCache:
    def __init__(self, experts: dict[tuple[int, int], PackedExpert], device: torch.device,
                 capacity_bytes: int, pinned_pool_bytes: int, async_copy: bool = False):
        if not experts or capacity_bytes < 0:
            raise ValueError("Experts are required and capacity must be nonnegative")
        self.experts, self.device = experts, device
        self.capacity_bytes, self.async_copy = capacity_bytes, async_copy
        self.n_layers = max(key[0] for key in experts) + 1
        self.layer_size = {layer: max(value.nbytes for key, value in experts.items() if key[0] == layer)
                           for layer in range(self.n_layers)}
        largest = max(self.layer_size.values())
        if pinned_pool_bytes < largest:
            raise ValueError(f"Pinned pool needs at least {largest} bytes for one packed expert")
        self.staging = torch.empty(largest, dtype=torch.uint8, pin_memory=True)
        self.scratch = Slot(torch.empty(largest, dtype=torch.uint8, device=device))
        per_layer = capacity_bytes // self.n_layers
        self.layer_capacity = {layer: min(per_layer // size, sum(key[0] == layer for key in experts))
                               for layer, size in self.layer_size.items()}
        self.slots: dict[int, list[Slot]] = {layer: [] for layer in self.layer_size}
        self.copy_stream = torch.cuda.Stream(device=device) if async_copy else None
        if self.copy_stream is not None:
            # Storage may be recycled from work queued on the allocating stream.
            self.copy_stream.wait_stream(torch.cuda.current_stream(device))
        self.staging_done: Any = None
        self.counter = 0
        self._timings: list[tuple[Any, Any, str]] = []
        self.stats: dict[str, int | float] = {"prefill_hits": 0, "prefill_misses": 0,
            "decode_hits": 0, "decode_misses": 0, "h2d_bytes": 0, "transfer_seconds": 0.0,
            "staging_seconds": 0.0, "dequant_seconds": 0.0, "wait_seconds": 0.0}

    def acquire(self, key: tuple[int, int], phase: str = "decode") -> ExpertLease:
        if phase not in {"prefill", "decode"}:
            raise ValueError("Unknown inference phase")
        expert = self.experts[key]
        self.counter += 1
        layer_slots = self.slots[key[0]]
        hit = next((slot for slot in layer_slots if slot.key == key), None)
        if hit is not None:
            self.stats[f"{phase}_hits"] += 1
            slot = hit
        else:
            self.stats[f"{phase}_misses"] += 1
            # Prefill may use every expert: cold prefill accesses bypass admission.
            if phase == "prefill" or self.layer_capacity[key[0]] == 0:
                slot = self.scratch
            elif len(layer_slots) < self.layer_capacity[key[0]]:
                slot = Slot(torch.empty(self.layer_size[key[0]], dtype=torch.uint8, device=self.device))
                if self.copy_stream is not None:
                    self.copy_stream.wait_stream(torch.cuda.current_stream(self.device))
                layer_slots.append(slot)
            else:
                available = [candidate for candidate in layer_slots if candidate.leases == 0]
                if not available:
                    raise RuntimeError("No evictable expert slot; a live lease cannot be overwritten")
                slot = min(available, key=lambda candidate: candidate.last_used)
            if slot.leases:
                raise RuntimeError("Packed scratch is still leased")
            self._copy(expert, slot)
            slot.key = key
        if slot.ready is not None:
            current = torch.cuda.current_stream(self.device)
            wait_begin, wait_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            wait_begin.record(current)
            current.wait_event(slot.ready)
            wait_end.record(current)
            self._timings.append((wait_begin, wait_end, "wait_seconds"))
        slot.last_used = self.counter
        slot.leases += 1
        return ExpertLease(self, slot, expert)

    def residency_snapshot(self, keys: tuple[tuple[int, int], ...]) -> frozenset[tuple[int, int]]:
        """Nonmutating owner-thread classification; it is not a cache access."""
        if len(set(keys)) != len(keys):
            raise ValueError("Expert route keys must be unique")
        for key in keys:
            if key not in self.experts:
                raise KeyError(key)
        return frozenset(key for key in keys if any(slot.key == key for slot in self.slots[key[0]]))

    def snapshot_and_reserve_hits(self, keys: tuple[tuple[int, int], ...],
                                  phase: str = "decode") -> tuple[frozenset, dict]:
        """Protect every original hit before a miss admission can change LRU."""
        hits = self.residency_snapshot(keys)
        reservations = {}
        try:
            for key in keys:
                if key in hits:
                    reservations[key] = self.acquire(key, phase)
        except BaseException:
            for lease in reservations.values():
                lease.release()
            raise
        return hits, reservations

    def _copy(self, expert: PackedExpert, slot: Slot) -> None:
        start_cpu = time.perf_counter()
        if self.staging_done is not None:
            self.staging_done.synchronize()
        offset = 0
        for name in ("gate", "up", "down"):
            packed = getattr(expert, name)
            # Read-only owned numpy bytes are never exposed as writable Torch storage.
            source = torch.from_numpy(np.array(packed.data, copy=True))
            self.staging[offset:offset + packed.nbytes].copy_(source)
            offset += packed.nbytes
        self.stats["staging_seconds"] += time.perf_counter() - start_cpu
        stream = self.copy_stream or torch.cuda.current_stream(self.device)
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(stream):
            if slot.done is not None:
                stream.wait_event(slot.done)
            begin.record(stream)
            slot.data[:offset].copy_(self.staging[:offset], non_blocking=True)
            end.record(stream)
        if not self.async_copy:
            end.synchronize()
        self.staging_done, slot.ready = end, end
        self.stats["h2d_bytes"] += offset
        self._timings.append((begin, end, "transfer_seconds"))

    def record_timing(self, begin: Any, end: Any, name: str) -> None:
        self._timings.append((begin, end, name))
        if len(self._timings) >= 2048:
            self.collect_timings()

    def collect_timings(self, synchronize: bool = False) -> None:
        if synchronize:
            torch.cuda.synchronize(self.device)
        pending = []
        for begin, end, name in self._timings:
            if end.query():
                self.stats[name] = self.stats.get(name, 0.0) + begin.elapsed_time(end) / 1000
            else:
                pending.append((begin, end, name))
        self._timings = pending

    def clear(self) -> None:
        if any(slot.leases for slots in self.slots.values() for slot in slots) or self.scratch.leases:
            raise RuntimeError("Cannot clear expert cache while leased")
        self.collect_timings(synchronize=True)
        for slots in self.slots.values():
            for slot in slots:
                slot.key = None

    def snapshot(self) -> dict:
        # No GPU synchronization here: monitor must not stall inference.
        return {**self.stats, "capacity_bytes": self.capacity_bytes,
                "allocated_bytes": sum(slot.data.numel() for slots in self.slots.values() for slot in slots),
                "scratch_bytes": self.scratch.data.numel(), "pinned_bytes": self.staging.numel(),
                "resident_experts": sum(slot.key is not None for slots in self.slots.values() for slot in slots),
                "storage": "packed", "policy": "per_layer_lru", "async_copy": self.async_copy}
