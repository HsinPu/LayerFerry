from types import SimpleNamespace
from copy import deepcopy

import pytest

from layerferry.config import EngineConfig
from layerferry.runtime import runner


class Owner:
    def __init__(self, error=None):
        self.closed = 0
        self.error = error

    def close(self):
        self.closed += 1
        if self.error:
            raise self.error


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setattr(runner, 'cpu_topology', lambda: {'gpu_locality': None})
    monkeypatch.setattr(runner.torch.cuda, 'is_available', lambda: False)
    result = runner.Engine(EngineConfig())
    result._state, result.ready = 'Idle', True
    result.model = SimpleNamespace(expert_layer_execute=None)
    result.store = SimpleNamespace(manifest=SimpleNamespace(n_experts_used=8, n_embd=2048))
    result.cache = SimpleNamespace(snapshot=lambda: {})
    result._effective_execution = tuple(deepcopy(getattr(result.config, key)) for key in
        ('expert_execution', 'cpu_backend', 'hybrid_buffers'))
    result.runtime_cpu_plan = runner.plan_cpu_memory(result.store.manifest, result.config)
    monkeypatch.setattr(runner.psutil, 'virtual_memory', lambda: SimpleNamespace(available=1 << 30))
    monkeypatch.setattr(runner.torch.cuda, 'mem_get_info', lambda *_: (1 << 30, 2 << 30))
    return result


def test_failed_candidate_preserves_live_dispatch_and_effective_config(engine, monkeypatch):
    old = Owner()
    engine.dispatcher = old
    engine.model.expert_layer_execute = old
    engine._effective_execution = tuple(deepcopy(getattr(engine.config, key)) for key in
        ('expert_execution', 'cpu_backend', 'hybrid_buffers'))
    candidate = Owner()
    monkeypatch.setattr('layerferry.backends.cpu_reference.CPUReferenceBackend', lambda *_: candidate)
    monkeypatch.setattr(runner, 'HybridExpertDispatcher', lambda *a, **k: (_ for _ in ()).throw(ValueError('candidate failed')))
    engine.config.expert_execution.mode = 'hybrid'
    with pytest.raises(ValueError, match='candidate failed'):
        engine.configure_expert_execution()
    assert old.closed == 0 and candidate.closed == 1
    assert engine.dispatcher is old and engine.model.expert_layer_execute is old
    assert engine.ready and engine.config.expert_execution.mode == 'gpu_only'


def test_active_inference_rejects_reconfiguration_without_closing(engine):
    old = Owner()
    engine.dispatcher = old
    with engine._generation_lock:
        with pytest.raises(RuntimeError, match='inference is active'):
            engine.configure_expert_execution()
    assert old.closed == 0


def test_successful_transaction_builds_before_retiring(engine, monkeypatch):
    old, new = Owner(), Owner()
    engine.dispatcher = old
    def construct(*_):
        assert old.closed == 0
        return new
    monkeypatch.setattr(runner, 'GPUOnlyDispatcher', construct)
    engine.configure_expert_execution()
    assert old.closed == 1 and engine.dispatcher is new
    assert engine.model.expert_layer_execute is new


def test_retire_failure_cleans_candidate_and_marks_not_ready(engine, monkeypatch):
    old, backend, new = Owner(RuntimeError('drain failed')), Owner(), Owner()
    engine.dispatcher, engine.cpu_backend = old, backend
    monkeypatch.setattr(runner, 'GPUOnlyDispatcher', lambda *_: new)
    with pytest.raises(RuntimeError, match='drain failed'):
        engine.configure_expert_execution()
    assert backend.closed == new.closed == 1
    assert not engine.ready and engine.status()['state'] == 'Error'


def test_failed_load_cleans_partial_model_and_can_retry(engine, monkeypatch):
    engine.ready = False
    dispatch, backend = Owner(), Owner()
    engine.dispatcher, engine.cpu_backend = dispatch, backend
    monkeypatch.setattr(runner.torch.cuda, 'synchronize', lambda *_: None)
    monkeypatch.setattr(engine, '_load_impl', lambda: (_ for _ in ()).throw(ValueError('late load failed')))
    with pytest.raises(ValueError, match='late load failed'):
        engine.load()
    assert dispatch.closed == backend.closed == 1
    assert engine.model is engine.store is engine.cache is engine.cpu_backend is None
    assert not engine.ready and engine.status()['error'] == 'late load failed'
    def retry():
        engine.ready, engine._state = True, 'Idle'
    monkeypatch.setattr(engine, '_load_impl', retry)
    engine.load()
    assert engine.ready and engine.status()['error'] is None


def test_unload_cuda_failure_still_closes_cpu_and_keeps_error(engine, monkeypatch):
    dispatch, backend = Owner(RuntimeError('CUDA error during dispatcher drain')), Owner()
    engine.dispatcher, engine.cpu_backend = dispatch, backend
    def poisoned(*_):
        assert not engine.ready and backend.closed == 1
        raise RuntimeError('CUDA error during synchronize')
    monkeypatch.setattr(runner.torch.cuda, 'synchronize', poisoned)
    with pytest.raises(RuntimeError, match='dispatcher drain') as failure:
        engine.unload()
    assert dispatch.closed == backend.closed == 1
    assert engine.dispatcher is engine.cpu_backend is engine.store is None
    assert not engine.ready and engine.status()['state'] == 'Error'
    assert any('synchronize' in note for note in failure.value.__notes__)


def test_load_failure_preserves_original_error_when_cuda_cleanup_fails(engine, monkeypatch):
    engine.ready = False
    backend = Owner()
    engine.cpu_backend = backend
    monkeypatch.setattr(engine, '_load_impl', lambda: (_ for _ in ()).throw(ValueError('original load failure')))
    monkeypatch.setattr(runner.torch.cuda, 'synchronize', lambda *_: (_ for _ in ()).throw(RuntimeError('CUDA poisoned')))
    with pytest.raises(ValueError, match='original load failure') as failure:
        engine.load()
    assert backend.closed == 1
    assert any('CUDA poisoned' in note for note in failure.value.__notes__)


def test_unload_success_clears_previous_error(engine, monkeypatch):
    monkeypatch.setattr(runner.torch.cuda, 'synchronize', lambda *_: None)
    engine._error = 'old error'
    engine.unload()
    assert engine.status()['state'] == 'Unloaded'
    assert engine.status()['error'] is None and not engine.ready


@pytest.mark.parametrize("section,field", [("cpu_backend", "scratch_mib"),
    ("hybrid_buffers", "pinned_mib"), ("hybrid_buffers", "gpu_workspace_mib")])
def test_loaded_budget_changes_rejected_without_retiring_or_changing_plans(engine, monkeypatch, section, field):
    old = Owner()
    engine.dispatcher = engine.model.expert_layer_execute = old
    engine.memory_plan = {"requested_budget_bytes": 123, "cpu_expert_enabled": False}
    before_startup, before_runtime = deepcopy(engine.memory_plan), deepcopy(engine.runtime_cpu_plan)
    original = getattr(getattr(engine.config, section), field)
    setattr(getattr(engine.config, section), field, original + 1)

    def unexpected_construction(*_):
        pytest.fail("Budget rejection must happen before constructing a replacement")
    monkeypatch.setattr(runner, 'GPUOnlyDispatcher', unexpected_construction)
    with pytest.raises(ValueError, match='unload and reload'):
        engine.configure_expert_execution()
    assert getattr(getattr(engine.config, section), field) == original
    assert engine.ready and engine.status()['state'] == 'Idle'
    assert engine.dispatcher is engine.model.expert_layer_execute is old and old.closed == 0
    assert engine.memory_plan == before_startup and engine.runtime_cpu_plan == before_runtime


@pytest.mark.parametrize("resource", ["RAM", "VRAM"])
def test_hybrid_enable_capacity_failure_rolls_back_before_backend_allocation(engine, monkeypatch, resource):
    old = Owner()
    engine.dispatcher = engine.model.expert_layer_execute = old
    before_runtime = deepcopy(engine.runtime_cpu_plan)
    engine.config.expert_execution.mode = 'hybrid'
    plan = runner.plan_cpu_memory(engine.store.manifest, engine.config)
    host_available = plan['hybrid_host_extra_budget_bytes'] - (resource == 'RAM')
    gpu_available = plan['hybrid_gpu_workspace_bytes'] - (resource == 'VRAM')
    monkeypatch.setattr(runner.psutil, 'virtual_memory', lambda: SimpleNamespace(available=host_available))
    monkeypatch.setattr(runner.torch.cuda, 'mem_get_info', lambda *_: (gpu_available, gpu_available))

    def unexpected_backend(*_):
        pytest.fail("Insufficient capacity must be rejected before constructing a backend")
    monkeypatch.setattr('layerferry.backends.cpu_reference.CPUReferenceBackend', unexpected_backend)
    with pytest.raises(RuntimeError, match=f'Insufficient {resource}'):
        engine.configure_expert_execution()
    assert engine.config.expert_execution.mode == 'gpu_only'
    assert engine.ready and engine.status()['state'] == 'Idle'
    assert engine.dispatcher is engine.model.expert_layer_execute is old and old.closed == 0
    assert engine.cpu_backend is None and engine.runtime_cpu_plan == before_runtime


def test_same_budget_hybrid_enable_checks_only_extra_capacity_and_preserves_load_plan(engine, monkeypatch):
    old, backend, hybrid, gpu = Owner(), Owner(), Owner(), Owner()
    engine.dispatcher = engine.model.expert_layer_execute = old
    engine.memory_plan = {"requested_budget_bytes": 2 << 30, "cpu_expert_enabled": False}
    startup_plan = deepcopy(engine.memory_plan)
    engine.config.expert_execution.mode = 'hybrid'
    expected = runner.plan_cpu_memory(engine.store.manifest, engine.config)
    monkeypatch.setattr(runner.psutil, 'virtual_memory', lambda: SimpleNamespace(
        available=expected['hybrid_host_extra_budget_bytes']))
    monkeypatch.setattr(runner.torch.cuda, 'mem_get_info', lambda *_: (
        expected['hybrid_gpu_workspace_bytes'], expected['hybrid_gpu_workspace_bytes']))
    monkeypatch.setattr('layerferry.backends.cpu_reference.CPUReferenceBackend', lambda *_: backend)
    monkeypatch.setattr(runner, 'HybridExpertDispatcher', lambda *a, **k: hybrid)
    monkeypatch.setattr(runner, 'GPUOnlyDispatcher', lambda *_: gpu)
    monkeypatch.setattr(runner, 'plan_memory', lambda *_: pytest.fail('Resident model must not be budgeted twice'))
    engine.configure_expert_execution()
    assert old.closed == 1 and engine.ready
    assert engine.dispatcher is engine.model.expert_layer_execute is hybrid
    assert engine.cpu_backend is backend and engine.runtime_cpu_plan == expected
    assert engine.metrics()['runtime_cpu_plan'] == expected
    assert engine.memory_plan == startup_plan
    engine.config.expert_execution.mode = 'gpu_only'
    engine.configure_expert_execution()
    assert hybrid.closed == backend.closed == 1
    assert engine.dispatcher is gpu and engine.runtime_cpu_plan['cpu_expert_enabled'] is False
    assert engine.memory_plan == startup_plan


def test_unload_clears_runtime_cpu_plan(engine, monkeypatch):
    monkeypatch.setattr(runner.torch.cuda, 'synchronize', lambda *_: None)
    engine.runtime_cpu_plan = {'cpu_expert_enabled': True}
    engine.unload()
    assert engine.runtime_cpu_plan == {} and engine.metrics()['runtime_cpu_plan'] == {}
