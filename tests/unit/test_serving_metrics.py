from types import SimpleNamespace

from layerferry.observability.metrics import HardwareSampler, empty_hardware


def test_missing_hardware_is_unknown_not_zero():
    sampler = HardwareSampler()
    hardware = sampler._sample()
    assert hardware == empty_hardware()
    assert all(value is None for group in hardware.values() for value in group.values())
    snapshot = sampler.snapshot()
    snapshot["hardware"]["gpu"]["name"] = "mutated"
    assert sampler.snapshot()["hardware"]["gpu"]["name"] is None


def test_unsupported_gpu_sensor_does_not_drop_available_fields():
    class FakeNVML:
        NVML_TEMPERATURE_GPU = 0
        NVML_PCIE_UTIL_TX_BYTES = 1
        NVML_PCIE_UTIL_RX_BYTES = 2

        def nvmlDeviceGetName(self, handle):
            return b"test GPU"

        def nvmlDeviceGetUtilizationRates(self, handle):
            return SimpleNamespace(gpu=33)

        def nvmlDeviceGetMemoryInfo(self, handle):
            return SimpleNamespace(used=10, total=20)

        def nvmlDeviceGetTemperature(self, handle, sensor):
            raise RuntimeError("unsupported")

        def nvmlDeviceGetPowerUsage(self, handle):
            return 45600

        def nvmlDeviceGetPcieThroughput(self, handle, direction):
            raise RuntimeError("unsupported")

    sampler = HardwareSampler()
    sampler._nvml, sampler._gpu = FakeNVML(), object()
    gpu = sampler._sample()["gpu"]
    assert gpu["name"] == "test GPU"
    assert gpu["utilization_percent"] == 33
    assert gpu["memory_used_bytes"] == 10
    assert gpu["power_w"] == 45.6
    assert gpu["temperature_c"] is None
    assert gpu["pcie_rx_bytes_per_second"] is None


def test_initial_cpu_and_disk_rates_require_a_measured_interval():
    class FakePsutil:
        @staticmethod
        def cpu_percent(interval=None):
            return 0.0

        @staticmethod
        def cpu_count():
            return 8

        @staticmethod
        def virtual_memory():
            return SimpleNamespace(used=100, total=200, available=100)

        @staticmethod
        def disk_io_counters():
            return SimpleNamespace(read_bytes=20, write_bytes=30)

    sampler = HardwareSampler()
    sampler._psutil = FakePsutil()
    first = sampler._sample()
    assert first["cpu"]["utilization_percent"] is None
    assert first["disk"]["read_bytes_per_second"] is None
    second = sampler._sample()
    assert second["cpu"]["utilization_percent"] == 0.0
    assert second["disk"]["read_bytes_per_second"] == 0.0
    assert second["ram"]["total_bytes"] == 200
