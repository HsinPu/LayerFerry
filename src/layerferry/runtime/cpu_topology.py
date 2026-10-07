"""Read-only CPU topology; unknown locality never becomes a placement claim."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import platform
import struct

import psutil


def _parse_numa_records(raw: bytes) -> list[dict]:
    nodes = []
    offset = 0
    while offset < len(raw):
        if len(raw) - offset < 8:
            raise ValueError("Truncated processor topology header")
        relation, size = struct.unpack_from("<II", raw, offset)
        if size < 8 or offset + size > len(raw):
            raise ValueError("Invalid processor topology record size")
        if relation in (1, 6):
            if size < 48:
                raise ValueError("Truncated NUMA affinity record")
            node = struct.unpack_from("<I", raw, offset + 8)[0]
            count = struct.unpack_from("<H", raw, offset + 30)[0] if relation == 6 else 1
            if count < 1 or 32 + count * 16 > size:
                raise ValueError("Invalid NUMA group affinity count")
            groups = []
            for index in range(count):
                mask, group = struct.unpack_from("<QH", raw, offset + 32 + index * 16)
                groups.append({"group": group, "mask": hex(mask), "logical_processors": mask.bit_count()})
            nodes.append({"node": node, "groups": groups})
        offset += size
    return nodes


def cpu_topology() -> dict:
    report = {"os": platform.system(), "build": platform.version(),
              "physical_cores": psutil.cpu_count(logical=False),
              "logical_processors": psutil.cpu_count(logical=True),
              "processor_groups": None, "numa_nodes": None, "process_groups": None,
              "gpu_locality": None, "placement_policy": "system", "errors": []}
    if platform.system() != "Windows":
        report["errors"].append("Windows group and NUMA API unavailable on this OS")
        return report
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    try:
        kernel.GetActiveProcessorGroupCount.restype = wintypes.WORD
        kernel.GetActiveProcessorCount.argtypes = [wintypes.WORD]
        kernel.GetActiveProcessorCount.restype = wintypes.DWORD
        report["processor_groups"] = [{"group": index, "count": kernel.GetActiveProcessorCount(index)}
            for index in range(kernel.GetActiveProcessorGroupCount())]
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.GetProcessGroupAffinity.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.WORD),
                                                   ctypes.POINTER(wintypes.WORD)]
        kernel.GetProcessGroupAffinity.restype = wintypes.BOOL
        count = wintypes.WORD(64)
        groups = (wintypes.WORD * 64)()
        if not kernel.GetProcessGroupAffinity(kernel.GetCurrentProcess(), ctypes.byref(count), groups):
            raise ctypes.WinError(ctypes.get_last_error())
        report["process_groups"] = list(groups)[:count.value]
    except (AttributeError, OSError) as error:
        report["errors"].append("processor_groups: " + str(error))
    try:
        query = kernel.GetLogicalProcessorInformationEx
        query.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD)]
        query.restype = wintypes.BOOL
        for relation in (6, 1):
            size = wintypes.DWORD(0)
            query(relation, None, ctypes.byref(size))
            if not size.value:
                continue
            data = ctypes.create_string_buffer(size.value)
            if not query(relation, data, ctypes.byref(size)):
                continue
            report["numa_nodes"] = _parse_numa_records(data.raw[:size.value])
            report["numa_query_relation"] = relation
            report["numa_groups_complete"] = relation == 6
            break
        if report["numa_nodes"] is None:
            raise ctypes.WinError(ctypes.get_last_error())
    except (AttributeError, OSError, ValueError) as error:
        report["errors"].append("numa_nodes: " + str(error))
    return report
