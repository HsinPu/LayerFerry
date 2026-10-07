import pytest
from layerferry.memory.planner import check_host_ram


def test_refuse_host_ram_before_owned_gguf_copy():
    with pytest.raises(RuntimeError, match="before GGUF copy"):
        check_host_ram(4 * 1024**3, 8 * 1024**3)


def test_report_conservative_host_load_budget():
    plan = check_host_ram(4 * 1024**3, 16 * 1024**3)
    assert plan["host_ram_budget_bytes"] == 9 * 1024**3
    assert plan["available_ram_bytes_at_load"] == 16 * 1024**3
