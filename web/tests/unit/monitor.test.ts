import { afterEach, describe, expect, it, vi } from 'vitest';
import { getJson } from '../../src/api/client';
import { loadMonitorRequests, mergeMonitorSnapshot } from '../../src/hooks/monitor';
import type { About, EngineStatus, Metrics, MonitorSnapshot, RequestPage, RequestSummary } from '../../src/types';

vi.mock('../../src/api/client', () => ({ getJson: vi.fn() }));
afterEach(() => vi.resetAllMocks());
const status = (id?: string): EngineStatus => ({ instance_id: id, state: 'Idle', ready: true,
  request_id: null, queue_length: 0, queue_capacity: 4 });
const metrics = (id?: string) => ({ instance_id: id, sample_time: 1, latest_request: null }) as Metrics;
const about = (id?: string) => ({ instance_id: id, model: { id: id ?? 'legacy' } }) as About;
const row = (id: string, sequence: number) => ({ id, sequence, status: 'completed' }) as RequestSummary;
function previous(count = 3): MonitorSnapshot {
  const lastMetrics = metrics('old');
  return { instanceId: 'old', status: status('old'), metrics: lastMetrics, about: about('old'),
    requests: Array.from({ length: count }, (_, index) => row('old-' + (count - index), count - index)).slice(0, 200),
    samples: [lastMetrics], error: null, lastUpdated: 1 };
}
const page = (id: string | undefined, data: RequestSummary[], next_cursor: number | null = null): RequestPage => ({ instance_id: id, data, next_cursor });

describe('monitor service lifetime', () => {
  it.each([3, 205])('replaces %i old requests with the new service first request', count => {
    const fresh = row('new-1', 1), freshMetrics = metrics('new');
    const result = mergeMonitorSnapshot(previous(count), {
      status: status('new'), metrics: freshMetrics, about: about('new'),
      requests: page('new', [fresh]), error: null,
    }, 10);
    expect(result.instanceId).toBe('new');
    expect(result.requests).toEqual([fresh]);
    expect(result.samples).toEqual([freshMetrics]);
    expect(result.about?.model.id).toBe('new');
    expect(result.lastUpdated).toBe(10);
  });
  it('keeps data on a total transient failure', () => {
    const before = previous(205);
    const result = mergeMonitorSnapshot(before, { error: 'temporary failure' }, 10);
    expect(result).toEqual({ ...before, error: 'temporary failure' });
  });
  it('keeps same-instance history when one endpoint fails', () => {
    const before = previous(), freshMetrics = metrics('old');
    const result = mergeMonitorSnapshot(before, { metrics: freshMetrics, error: 'requests failed' }, 10);
    expect(result.requests).toBe(before.requests);
    expect(result.about).toBe(before.about);
    expect(result.samples).toEqual([...before.samples, freshMetrics]);
    expect(result.lastUpdated).toBe(1);
  });
  it('removes unavailable old-instance fields before a later successful retry', () => {
    const partial = mergeMonitorSnapshot(previous(), { status: status('new'), error: 'other endpoints failed' }, 10);
    expect(partial.instanceId).toBe('new');
    expect(partial.metrics).toBeNull(); expect(partial.about).toBeNull();
    expect(partial.requests).toEqual([]); expect(partial.samples).toEqual([]);
    expect(partial.lastUpdated).toBeNull();
    const recovered = mergeMonitorSnapshot(partial, { about: about('new'),
      requests: page('new', [row('new-1', 1)]), error: null }, 20);
    expect(recovered.status).toBe(partial.status);
    expect(recovered.about?.model.id).toBe('new'); expect(recovered.requests[0].id).toBe('new-1');
  });
  it('refuses a poll spanning two service instances', () => {
    const before = previous();
    expect(() => mergeMonitorSnapshot(before, { status: status('new'), metrics: metrics('old'), error: null }, 10)).toThrow('一致');
    expect(before.instanceId).toBe('old'); expect(before.requests).toHaveLength(3);
  });
  it('refuses a mix of legacy and identified responses', () => {
    expect(() => mergeMonitorSnapshot(previous(), { status: status('new'), metrics: metrics(), error: null }, 10)).toThrow('一致');
  });
  it('accepts a coherent legacy backend without instance metadata', () => {
    const before = { ...previous(), instanceId: undefined };
    const result = mergeMonitorSnapshot(before, { status: status(), metrics: metrics(),
      requests: page(undefined, [row('legacy-new', 4)]), about: about(), error: null }, 10);
    expect(result.requests.map(item => item.id)).toEqual(['legacy-new', 'old-3', 'old-2', 'old-1']);
  });
  it('clears an identified lifetime when reconnecting to a legacy service', () => {
    const result = mergeMonitorSnapshot(previous(), { status: status(),
      requests: page(undefined, [row('legacy-1', 1)]), error: null }, 10);
    expect(result.instanceId).toBeUndefined(); expect(result.requests[0].id).toBe('legacy-1');
    expect(result.about).toBeNull(); expect(result.samples).toEqual([]);
  });
  it('retains bounded samples and request status updates within one instance', () => {
    const before = previous(); before.samples = Array.from({ length: 120 }, () => metrics('old'));
    const updated = { ...before.requests[0], status: 'cancelled' };
    const result = mergeMonitorSnapshot(before, { requests: page('old', [updated]), metrics: metrics('old'), error: null }, 10);
    expect(result.samples).toHaveLength(120); expect(result.requests).toHaveLength(3);
    expect(result.requests[0].status).toBe('cancelled');
  });
});

describe('monitor hydration', () => {
  it('fetches the second page again after a restart', async () => {
    vi.mocked(getJson).mockResolvedValueOnce(page('new', [row('new-150', 150)], 51))
      .mockResolvedValueOnce(page('new', [row('new-50', 50)]));
    const result = await loadMonitorRequests(new AbortController().signal, true, 'old');
    expect(result.data.map(item => item.id)).toEqual(['new-150', 'new-50']);
    expect(vi.mocked(getJson).mock.calls[1][0]).toBe('/api/requests?limit=100&cursor=51');
  });
  it('fetches both pages for initial hydration', async () => {
    vi.mocked(getJson).mockResolvedValueOnce(page('new', [row('new-150', 150)], 51))
      .mockResolvedValueOnce(page('new', [row('new-50', 50)]));
    expect((await loadMonitorRequests(new AbortController().signal, false)).data).toHaveLength(2);
  });
  it('does not refetch a second page on normal same-instance polls', async () => {
    vi.mocked(getJson).mockResolvedValueOnce(page('old', [row('old-200', 200)], 101));
    await loadMonitorRequests(new AbortController().signal, true, 'old');
    expect(getJson).toHaveBeenCalledTimes(1);
  });
  it('rejects pagination spanning a restart and rehydrates on retry', async () => {
    vi.mocked(getJson).mockResolvedValueOnce(page('old', [row('old-200', 200)], 101))
      .mockResolvedValueOnce(page('new', [row('new-100', 100)]));
    await expect(loadMonitorRequests(new AbortController().signal, false)).rejects.toThrow('分頁');
    vi.mocked(getJson).mockResolvedValueOnce(page('new', [row('new-200', 200)], 101))
      .mockResolvedValueOnce(page('new', [row('new-100', 100)]));
    const result = await loadMonitorRequests(new AbortController().signal, false);
    expect(result.instance_id).toBe('new');
    expect(result.data.map(item => item.id)).toEqual(['new-200', 'new-100']);
  });
});
