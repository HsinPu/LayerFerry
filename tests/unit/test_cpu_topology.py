import struct

import pytest

from layerferry.runtime.cpu_topology import _parse_numa_records, cpu_topology


def record(relation, node, masks):
    raw = bytearray(32 + 16 * len(masks))
    struct.pack_into("<III", raw, 0, relation, len(raw), node)
    struct.pack_into("<H", raw, 30, len(masks))
    for index, (group, mask) in enumerate(masks):
        struct.pack_into("<QH", raw, 32 + 16 * index, mask, group)
    return bytes(raw)


def test_numa_node_can_span_multiple_processor_groups():
    parsed = _parse_numa_records(record(6, 2, [(0, 0xf), (1, 0x3)]))
    assert parsed == [{"node": 2, "groups": [
        {"group": 0, "mask": "0xf", "logical_processors": 4},
        {"group": 1, "mask": "0x3", "logical_processors": 2}]}]


def test_legacy_numa_record_does_not_treat_reserved_word_as_count():
    data = bytearray(record(1, 0, [(1, 0xff)]))
    struct.pack_into("<H", data, 30, 0)
    assert _parse_numa_records(bytes(data))[0]["groups"][0]["group"] == 1


@pytest.mark.parametrize("raw", [b"x", struct.pack("<II", 6, 7), struct.pack("<II", 6, 96),
                                  record(6, 0, [])])
def test_truncated_topology_cannot_create_locality_claim(raw):
    with pytest.raises(ValueError):
        _parse_numa_records(raw)


def test_live_topology_keeps_gpu_locality_unknown():
    report = cpu_topology()
    assert report["logical_processors"] > 0
    assert report["gpu_locality"] is None
    assert report["placement_policy"] == "system"
