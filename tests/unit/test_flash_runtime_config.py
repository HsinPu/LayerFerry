from pathlib import Path
from types import SimpleNamespace
import math
import pytest
from tests.flash_fixture import make_flash
from layerferry.config import load_config
from layerferry.weights.store import GGUFModelStore
from layerferry.memory.planner import plan_memory
from layerferry.runtime.runner import Engine


def flash_config():
    return load_config(Path(__file__).parents[2]/"configs/qwen38-flash-next-gpu.yaml")


def test_flash_requires_explicit_reference_precision_and_gpu_dispatch():
    config=flash_config()
    assert config.model.compute_dtype=="float32"
    assert Engine(config).about()["model"]["compute_dtype"]=="float32"
    config.model.compute_dtype="float16"
    with pytest.raises(ValueError,match="requires float32"): config.validate()
    config.model.compute_dtype="float32";config.expert_execution.mode="hybrid"
    with pytest.raises(ValueError,match="hybrid CPU"): config.validate()


def test_flash_budget_excludes_mapped_table_and_includes_recurrence(tmp_path):
    first,_,_,_=make_flash(tmp_path,experts_q2=True)
    store=GGUFModelStore(first)
    config=flash_config();config.runtime.max_context=32;config.runtime.prefill_chunk_tokens=8
    budget=plan_memory(store,config,22*1024**3,22*1024**3)
    assert budget["nonexpert_dense_bytes"]==sum(math.prod(t.shape)*4 for t in store.tensors.values())
    assert budget["mapped_row_table_bytes"]==256*32*4
    assert budget["recurrent_state_max_bytes"]==4096+1536+9216
    assert budget["indexer_kv_max_bytes"]==2048
    assert budget["kv_max_bytes"]==20992
    assert budget["fp16_expert_workspace_bytes"]==0
    assert budget["fp32_expert_workspace_bytes"]==128*64*4*3
    store.close()
