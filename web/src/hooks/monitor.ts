import { useEffect, useState } from 'react';
import { getJson } from '../api/client';
import type { About, EngineStatus, Metrics, MonitorSnapshot, RequestPage, RequestSummary } from '../types';

export function mergeRequests(previous: RequestSummary[], current: RequestSummary[], limit = 200): RequestSummary[] {
  const byId = new Map(previous.map(row => [row.id, row]));
  current.forEach(row => byId.set(row.id, row));
  return [...byId.values()].sort((a, b) => b.sequence - a.sequence).slice(0, limit);
}

export interface MonitorPoll {
  status?: EngineStatus; metrics?: Metrics; requests?: RequestPage; about?: About;
  error: string | null;
}
function pollIdentity(poll: MonitorPoll) {
  const responses = [poll.status, poll.metrics, poll.requests, poll.about].filter(value => value !== undefined);
  const ids = new Set(responses.map(value => value.instance_id));
  if (ids.size > 1) throw new Error('服務已重新啟動，等待一致的監控快照');
  return { present: responses.length > 0, id: responses[0]?.instance_id };
}

/** A request sequence belongs to one service instance, never to a previous process. */
export function mergeMonitorSnapshot(previous: MonitorSnapshot, poll: MonitorPoll, now: number): MonitorSnapshot {
  const identity = pollIdentity(poll);
  const restarted = identity.present && identity.id !== previous.instanceId;
  const base: MonitorSnapshot = restarted ? {
    status: null, metrics: null, requests: [], about: null, samples: [], error: null, lastUpdated: null,
  } : previous;
  return {
    instanceId: identity.present ? identity.id : previous.instanceId,
    status: poll.status ?? base.status,
    metrics: poll.metrics ?? base.metrics,
    requests: poll.requests ? mergeRequests(base.requests, poll.requests.data) : base.requests,
    about: poll.about ?? base.about,
    samples: poll.metrics ? [...base.samples, poll.metrics].slice(-120) : base.samples,
    error: poll.error,
    lastUpdated: poll.error ? base.lastUpdated : now,
  };
}

export async function loadMonitorRequests(signal: AbortSignal, hydrated: boolean, instanceId?: string): Promise<RequestPage> {
  const first = await getJson<RequestPage>('/api/requests?limit=100', signal);
  if ((!hydrated || first.instance_id !== instanceId) && first.next_cursor !== null) {
    const second = await getJson<RequestPage>(`/api/requests?limit=100&cursor=${first.next_cursor}`, signal);
    if (second.instance_id !== first.instance_id) throw new Error('服務已重新啟動，請求分頁需要重新載入');
    return { ...first, data: [...first.data, ...second.data] };
  }
  return first;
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
    let instanceId: string | undefined;
    async function poll() {
      if (!alive || document.hidden || running) return;
      running = true;
      const currentController = new AbortController();
      controller = currentController;
      const signal = currentController.signal;
      const timeout = setTimeout(() => currentController.abort(), 8000);
      const needsAbout = Date.now() - lastAbout > 30000;
      try {
        const results = await Promise.allSettled([
          getJson<EngineStatus>('/api/status', signal),
          getJson<Metrics>('/api/metrics', signal),
          loadMonitorRequests(signal, hydratedRequests, instanceId),
          needsAbout ? getJson<About>('/api/about', signal) : Promise.resolve(null),
        ]);
        if (!alive || document.hidden) return;
        const [status, metrics, requests, about] = results;
        const failed = results.find(result => result.status === 'rejected');
        const update: MonitorPoll = {
          status: status.status === 'fulfilled' ? status.value : undefined,
          metrics: metrics.status === 'fulfilled' ? metrics.value : undefined,
          requests: requests.status === 'fulfilled' ? requests.value : undefined,
          about: about.status === 'fulfilled' ? about.value ?? undefined : undefined,
          error: failed?.status === 'rejected' ? `監控連線失敗：${failed.reason instanceof Error ? failed.reason.message : '無法取得快照'}` : null,
        };
        const identity = pollIdentity(update);
        // A new model/config must not inherit the previous instance's 30s about cache.
        if (identity.present && identity.id !== instanceId && !needsAbout) {
          try { update.about = await getJson<About>('/api/about', signal); }
          catch (error) { update.error ??= `監控連線失敗：${error instanceof Error ? error.message : '無法取得快照'}`; }
        }
        if (!alive || document.hidden) return;
        const acceptedIdentity = pollIdentity(update);
        if (acceptedIdentity.present && acceptedIdentity.id !== instanceId) {
          hydratedRequests = false; lastAbout = 0;
        }
        if (acceptedIdentity.present) instanceId = acceptedIdentity.id;
        if (update.requests) hydratedRequests = true;
        if (update.about) lastAbout = Date.now();
        setSnapshot(previous => mergeMonitorSnapshot(previous, update, Date.now()));
      } catch (error) {
        if (alive && !document.hidden) setSnapshot(previous => ({ ...previous,
          error: `監控連線失敗：${error instanceof Error ? error.message : '無法取得快照'}` }));
      } finally {
        clearTimeout(timeout); running = false;
        if (alive && !document.hidden) timer = setTimeout(poll, 1000);
      }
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
