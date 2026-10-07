import asyncio

from layerferry.runtime.runner import Engine
from layerferry.serving.worker import InferenceWorker, hybrid_summary


def test_request_hybrid_counters_are_bounded_and_finite():
    row = hybrid_summary({'mode': 'hybrid', 'cpu_miss_fraction': .5, 'overlap_enabled': True,
        'overlap_measured': False, 'cpu_submitted_groups': 3, 'cpu_finished_groups': 3,
        'cpu_kernel_seconds': float('nan'), 'gpu_finished_groups': True, 'route_misses': -1,
        'cpu_backend': {'prompt': 'should not enter history'}, 'unknown': 'text',
        'buffers': {'result_h2d_bytes': 32, 'unknown': 'text', 'input_wait_seconds': float('inf')}})
    assert row == {'mode': 'hybrid', 'cpu_miss_fraction': .5, 'overlap_enabled': True,
        'overlap_measured': False, 'cpu_submitted_groups': 3, 'cpu_finished_groups': 3,
        'buffers': {'result_h2d_bytes': 32}}


def test_engine_delta_includes_submitted_counts_without_claiming_measured_overlap():
    result = Engine._hybrid_delta({'cpu_submitted_groups': 10}, {'cpu_submitted_groups': 14,
        'gpu_submitted_groups': 3, 'overlap_enabled': True})
    assert result['cpu_submitted_groups'] == 4 and result['gpu_submitted_groups'] == 3
    assert result['overlap_enabled'] is True and result['overlap_measured'] is False


def test_completed_history_retains_hybrid_counters():
    class Model:
        def generate(self, *args, **kwargs):
            yield {'type': 'token', 'content': 'hello'}
            yield {'type': 'end', 'prompt_tokens': 1, 'completion_tokens': 1, 'finish_reason': 'stop',
                'hybrid': {'mode': 'hybrid', 'cpu_finished_groups': 8, 'cpu_backend': {'big': 'dump'}}}
    async def check():
        worker = InferenceWorker(Model())
        try:
            job = worker.submit('cpu-history', [], {}, 'api', 1)
            while (await asyncio.wait_for(job.events.get(), 3))['type'] != '_complete':
                pass
            assert worker.recent()['data'][0]['hybrid'] == {'mode': 'hybrid', 'cpu_finished_groups': 8}
        finally:
            await asyncio.to_thread(worker.close)
    asyncio.run(check())
