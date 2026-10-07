import { useState } from 'react';
import type { ReactNode } from 'react';
export function Icon({ name, size = 20 }: { name: 'chat' | 'monitor' | 'about' | 'plus' | 'arrow' | 'stop' | 'sun' | 'moon' | 'attach' | 'export' | 'copy'; size?: number }) {
  const paths: Record<typeof name, ReactNode> = {
    chat: <><path d="M21 11.5a8.4 8.4 0 0 1-.9 3.8 8.5 8.5 0 0 1-7.6 4.7 8.4 8.4 0 0 1-3.8-.9L3 21l1.9-5.7a8.4 8.4 0 0 1-.9-3.8 8.5 8.5 0 0 1 4.7-7.6 8.4 8.4 0 0 1 3.8-.9h.5a8.5 8.5 0 0 1 8 8v.5Z" /></>,
    monitor: <><path d="M3 3v18h18M4 15l5-5 4 3 7-8" /></>,
    about: <><circle cx="12" cy="12" r="9" /><path d="M12 11v6M12 7h.01" /></>,
    plus: <path d="M12 5v14M5 12h14" />,
    arrow: <path d="M12 19V5M5 12l7-7 7 7" />,
    stop: <rect x="6" y="6" width="12" height="12" rx="1" />,
    sun: <><circle cx="12" cy="12" r="4" /><path d="M12 2v2M12 20v2M2 12h2M20 12h2M5 5l1.5 1.5M17.5 17.5 19 19M5 19l1.5-1.5M17.5 6.5 19 5" /></>,
    moon: <path d="M20 15.5A9 9 0 0 1 8.5 4 9 9 0 1 0 20 15.5Z" />,
    attach: <path d="m8 13 6-6a3 3 0 0 1 4 4L9 20a5 5 0 0 1-7-7L13 2" />,
    export: <><path d="M12 3v12M7 10l5 5 5-5M4 15v6h16v-6" /></>,
    copy: <><rect x="8" y="8" width="12" height="13" rx="2" /><path d="M16 8V3H3v13h5" /></>,
  };
  return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{paths[name]}</svg>;
}
export function CopyButton({ text, label = '複製' }: { text: string; label?: string }) {
  const [result, setResult] = useState<string | null>(null);
  async function copy() {
    try { await navigator.clipboard.writeText(text); setResult('已複製'); } catch { setResult('複製失敗，請手動選取'); }
    setTimeout(() => setResult(null), 3000);
  }
  return <button className="text-button" onClick={copy} aria-label={label}><Icon name="copy" size={14} /><span aria-live="polite">{result ?? label}</span></button>;
}
export function MetricCard({ label, value, detail, children }: { label: string; value: ReactNode; detail?: ReactNode; children?: ReactNode }) {
  return <article className="metric-card"><h3>{label}</h3><div className="metric-value">{value}</div>{detail && <div className="metric-detail">{detail}</div>}{children}</article>;
}
export const number = (value: number | null | undefined, digits = 1, suffix = '') => value == null || !Number.isFinite(value) ? 'N/A' : `${value.toLocaleString('zh-TW', { maximumFractionDigits: digits })}${suffix}`;
export const bytes = (value: number | null | undefined) => {
  if (value == null || !Number.isFinite(value)) return 'N/A';
  if (value >= 1024 ** 3) return `${number(value / 1024 ** 3, 2)} GiB`;
  if (value >= 1024 ** 2) return `${number(value / 1024 ** 2, 1)} MiB`;
  if (value >= 1024) return `${number(value / 1024, 1)} KiB`;
  return `${number(value, 0)} bytes`;
};
export const seconds = (value: number | null | undefined) => number(value, 2, ' s');
export function ratio(hits: number | null | undefined, misses: number | null | undefined): number | null { return hits == null || misses == null || hits + misses === 0 ? null : hits / (hits + misses); }
export function TimeSeries({ values, label, max }: { values: (number | null | undefined)[]; label: string; max?: number }) {
  const valid = values.filter((value): value is number => value != null && Number.isFinite(value));
  if (!valid.length) return <div className="chart-empty">等待可用樣本</div>;
  const ceiling = Math.max(max ?? 0, ...valid, 1);
  const segments: string[] = []; let points: string[] = [];
  values.forEach((value, index) => {
    if (value == null || !Number.isFinite(value)) { if (points.length) segments.push(points.join(' ')); points = []; return; }
    points.push(`${(index / Math.max(values.length - 1, 1)) * 300},${58 - Math.min(value / ceiling, 1) * 50}`);
  });
  if (points.length) segments.push(points.join(' '));
  return <svg className="time-series" viewBox="0 0 300 64" role="img" aria-label={`${label}，${valid.length} 個樣本，最近 ${number(valid[valid.length - 1], 2)}`} preserveAspectRatio="none"><path d="M0 58H300" className="chart-baseline" />{segments.map((segment, i) => <polyline key={i} points={segment} fill="none" stroke="currentColor" strokeWidth="2" vectorEffect="non-scaling-stroke" />)}</svg>;
}
export function EngineBadge({ state, ready }: { state?: string; ready?: boolean }) {
  const labels: Record<string, string> = { unloaded: '未載入', loading: '載入中', idle: '待命', queued: '排隊中', prefill: '預填充', decode: '生成中', error: '引擎錯誤' };
  return <span className={`engine-badge ${ready ? 'ready' : ''}`}><span className="status-dot" />{labels[state?.toLowerCase() ?? ''] ?? state ?? '連線中'}</span>;
}
