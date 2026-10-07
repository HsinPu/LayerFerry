import { useEffect, useState } from 'react';
import { getJson } from '../api/client';
import type { About, EngineStatus, Metrics, MonitorSnapshot, RequestSummary } from '../types';

export function mergeRequests(previous: RequestSummary[], current: RequestSummary[], limit = 200): RequestSummary[] {
  const byId = new Map(previous.map(row => [row.id, row]));
  current.forEach(row => byId.set(row.id, row));
  return [...byId.values()].sort((a, b) => b.sequence - a.sequence).slice(0, limit);
}
export function useMonitor(): MonitorSnapshot {
  const [snapshot, setSnapshot] = useState<MonitorSnapshot>({ status: null, metrics: null, requests: [], about: null, error: null, lastUpdated: null, samples: [] });
  useEffect(() => {
    let alive = true;
    let timer: ReturnType<typeof setTimeout>;
    let controller: AbortController | null = null;
    let lastAbout = 0;
    let running = false;
    let hydratedRequests = false;
    async function recentRequests(signal: AbortSignal) {
      const first = await getJson<{ data: RequestSummary[]; next_cursor: number | null }>('/api/requests?limit=100', signal);
      if (!hydratedRequests && first.next_cursor !== null) {
        const second = await getJson<{ data: RequestSummary[]; next_cursor: number | null }>(`/api/requests?limit=100&cursor=${first.next_cursor}`, signal);
        hydratedRequests = true;
        return { ...first, data: [...first.data, ...second.data] };
      }
      hydratedRequests = true;
      return first;
    }
    async function poll() {
      if (!alive || document.hidden || running) return;
      running = true; controller = new AbortController();
      const signal = controller.signal;
      const timeout = setTimeout(() => controller?.abort(), 8000);
      const needsAbout = Date.now() - lastAbout > 30000;
      const results = await Promise.allSettled([
        getJson<EngineStatus>('/api/status', signal),
        getJson<Metrics>('/api/metrics', signal),
        recentRequests(signal),
        needsAbout ? getJson<About>('/api/about', signal) : Promise.resolve(null),
      ]);
      clearTimeout(timeout); running = false;
      if (!alive || document.hidden) return;
      const [status, metrics, requests, about] = results;
      const failed = results.find(result => result.status === 'rejected');
      if (about.status === 'fulfilled' && about.value) lastAbout = Date.now();
      setSnapshot(previous => ({
        status: status.status === 'fulfilled' ? status.value : previous.status,
        metrics: metrics.status === 'fulfilled' ? metrics.value : previous.metrics,
        requests: requests.status === 'fulfilled' ? mergeRequests(previous.requests, requests.value.data) : previous.requests,
        about: about.status === 'fulfilled' && about.value ? about.value : previous.about,
        samples: metrics.status === 'fulfilled' ? [...previous.samples, metrics.value].slice(-120) : previous.samples,
        error: failed?.status === 'rejected' ? `監控連線失敗：${failed.reason instanceof Error ? failed.reason.message : '無法取得快照'}` : null,
        lastUpdated: failed ? previous.lastUpdated : Date.now(),
      }));
      timer = setTimeout(poll, 1000);
    }
    function visibility() {
      clearTimeout(timer);
      if (document.hidden) controller?.abort();
      else if (running) timer = setTimeout(visibility, 100);
      else void poll();
    }
    void poll(); document.addEventListener('visibilitychange', visibility);
    return () => { alive = false; clearTimeout(timer); controller?.abort(); document.removeEventListener('visibilitychange', visibility); };
  }, []);
  return snapshot;
}
