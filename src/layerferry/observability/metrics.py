"""NVML/psutil snapshots sampled independently of inference and HTTP threads."""

from __future__ import annotations

import copy
import threading
import time
from typing import Any


def empty_hardware() -> dict:
    return {
        "gpu": {"name": None, "utilization_percent": None,
                "memory_used_bytes": None, "memory_total_bytes": None,
                "temperature_c": None, "power_w": None,
                "pcie_tx_bytes_per_second": None, "pcie_rx_bytes_per_second": None},
        "cpu": {"utilization_percent": None, "count": None},
        "ram": {"used_bytes": None, "total_bytes": None, "available_bytes": None},
        "disk": {"read_bytes_per_second": None, "write_bytes_per_second": None},
    }


class HardwareSampler:
    def __init__(self, interval: float = 1.0, gpu_index: int = 0):
        self.interval = interval
        self.gpu_index = gpu_index
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._snapshot = {"sample_time": None, "hardware": empty_hardware()}
        self._disk_previous: tuple[float, Any] | None = None
        self._nvml = None
        self._gpu = None
        self._psutil = None
        self._cpu_primed = False

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="layerferry-monitor", daemon=True)
            self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join()

    def snapshot(self) -> dict:
        with self._lock:
            return copy.deepcopy(self._snapshot)

    def _run(self) -> None:
        try:
            import psutil
            self._psutil = psutil
        except ImportError:
            pass
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nvml = pynvml
            self._gpu = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
        except Exception:
            pass
        try:
            while not self._stop.is_set():
                hardware = self._sample()
                with self._lock:
                    self._snapshot = {"sample_time": time.time(), "hardware": hardware}
                self._stop.wait(self.interval)
        finally:
            if self._nvml:
                try:
                    self._nvml.nvmlShutdown()
                except Exception:
                    pass

    def _sample(self) -> dict:
        hardware = empty_hardware()
        psutil = self._psutil
        if psutil:
            try:
                cpu = psutil.cpu_percent(interval=None)
                hardware["cpu"] = {
                    "utilization_percent": cpu if self._cpu_primed else None,
                    "count": psutil.cpu_count(),
                }
                self._cpu_primed = True
                ram = psutil.virtual_memory()
                hardware["ram"] = {"used_bytes": ram.used, "total_bytes": ram.total,
                                   "available_bytes": ram.available}
                now = time.perf_counter()
                counters = psutil.disk_io_counters()
                if counters is not None:
                    if self._disk_previous:
                        previous_at, previous = self._disk_previous
                        elapsed = now - previous_at
                        if elapsed > 0:
                            hardware["disk"] = {
                                "read_bytes_per_second": max(0, counters.read_bytes - previous.read_bytes) / elapsed,
                                "write_bytes_per_second": max(0, counters.write_bytes - previous.write_bytes) / elapsed,
                            }
                    self._disk_previous = (now, counters)
            except Exception:
                pass
        nvml, gpu = self._nvml, self._gpu
        if nvml and gpu is not None:
            calls = {
                "name": lambda: nvml.nvmlDeviceGetName(gpu),
                "utilization_percent": lambda: nvml.nvmlDeviceGetUtilizationRates(gpu).gpu,
                "memory_used_bytes": lambda: nvml.nvmlDeviceGetMemoryInfo(gpu).used,
                "memory_total_bytes": lambda: nvml.nvmlDeviceGetMemoryInfo(gpu).total,
                "temperature_c": lambda: nvml.nvmlDeviceGetTemperature(gpu, nvml.NVML_TEMPERATURE_GPU),
                "power_w": lambda: nvml.nvmlDeviceGetPowerUsage(gpu) / 1000,
                "pcie_tx_bytes_per_second": lambda: nvml.nvmlDeviceGetPcieThroughput(gpu, nvml.NVML_PCIE_UTIL_TX_BYTES) * 1024,
                "pcie_rx_bytes_per_second": lambda: nvml.nvmlDeviceGetPcieThroughput(gpu, nvml.NVML_PCIE_UTIL_RX_BYTES) * 1024,
            }
            for key, call in calls.items():
                try:
                    value = call()
                    hardware["gpu"][key] = value.decode() if isinstance(value, bytes) else value
                except Exception:
                    pass
        return hardware
