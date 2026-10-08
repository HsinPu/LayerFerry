import pytest
from layerferry.memory.planner import check_host_ram


def test_refuse_host_ram_before_owned_gguf_copy():
    with pytest.raises(RuntimeError, match="before GGUF copy"):
        check_host_ram(4 * 1024**3, 8 * 1024**3)


def test_report_conservative_host_load_budget():
    plan = check_host_ram(4 * 1024**3, 16 * 1024**3)
    assert plan["host_ram_budget_bytes"] == 9 * 1024**3
    assert plan["available_ram_bytes_at_load"] == 16 * 1024**3


def test_hybrid_capacity_includes_cpu_pinned_and_gpu_arena():
    from types import SimpleNamespace
    from layerferry.config import EngineConfig
    from layerferry.memory.planner import plan_cpu_memory
    config = EngineConfig()
    manifest = SimpleNamespace(n_embd=2048, n_experts_used=8)
    baseline = plan_cpu_memory(manifest, config)
    assert baseline["hybrid_gpu_workspace_bytes"] == 0
    assert baseline["hybrid_host_extra_budget_bytes"] == 0
    config.expert_execution.mode = "hybrid"
    plan = plan_cpu_memory(manifest, config)
    assert plan["hybrid_pinned_bytes"] == 24576
    assert plan["hybrid_gpu_workspace_bytes"] == 57344
    assert plan["cpu_workspace_budget_bytes"] == 64 * 1024**2
    assert plan["hybrid_host_extra_budget_bytes"] > plan["cpu_workspace_budget_bytes"]


def test_hybrid_rejects_undersized_transfer_budget():
    from types import SimpleNamespace
    from layerferry.config import EngineConfig
    from layerferry.memory.planner import plan_cpu_memory
    config = EngineConfig()
    config.expert_execution.mode = "hybrid"
    with pytest.raises(RuntimeError, match="pinned"):
        plan_cpu_memory(SimpleNamespace(n_embd=2**24, n_experts_used=8), config)


def test_extra_host_pool_budget_is_checked_before_load():
    extra = 64 * 1024**2
    assert check_host_ram(1024, 2 * 1024**3, extra)["host_ram_budget_bytes"] == 2 * 1024 + 1024**3 + extra
    with pytest.raises(RuntimeError, match="before GGUF copy"):
        check_host_ram(1024, 1024**3 + extra, extra)


def test_fp32_kv_budget_uses_head_dim_and_includes_growth_and_logits():
    from types import SimpleNamespace
    from layerferry.config import EngineConfig
    from layerferry.memory.planner import plan_memory
    config = EngineConfig()
    manifest = SimpleNamespace(n_embd=2048, n_ff=768, n_layers=48, n_experts_used=8,
        n_heads=32, n_kv_heads=4, head_dim=128, vocab_size=151936)
    store = SimpleNamespace(manifest=manifest, tensors={}, experts={0: SimpleNamespace(nbytes=1024)},
                            expert_nbytes=1024)
    plan = plan_memory(store, config, 22 * 1024**3, 22 * 1024**3)
    assert plan["kv_max_bytes"] == 96 * 1024**2
    assert plan["kv_growth_temporary_bytes"] == 2 * 1024**2
    assert plan["fp16_expert_workspace_bytes"] == 0
    assert plan["fp32_expert_workspace_bytes"] == 2048 * 768 * 4 * 3
    assert plan["logits_temporary_bytes"] == 8 * 151936 * 8
    with pytest.raises(RuntimeError, match="Insufficient VRAM"):
        plan_memory(store, config, plan["requested_budget_bytes"] - 1, 22 * 1024**3)
