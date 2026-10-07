import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { MonitorPage } from '../../src/pages/MonitorPage';
import { AboutPage } from '../../src/pages/AboutPage';
import type { About, Hardware, HybridMetrics, Metrics, MonitorSnapshot } from '../../src/types';

const hardware: Hardware = {
  gpu: { name: 'GPU fixture', utilization_percent: 42, memory_used_bytes: 1024 ** 3,
    memory_total_bytes: 8 * 1024 ** 3, temperature_c: 50, power_w: 80,
    pcie_tx_bytes_per_second: null, pcie_rx_bytes_per_second: null },
  cpu: { utilization_percent: 95, count: 72 },
  ram: { used_bytes: 8 * 1024 ** 3, total_bytes: 128 * 1024 ** 3, available_bytes: null },
  disk: { read_bytes_per_second: null, write_bytes_per_second: null },
};
function metrics(hybrid?: HybridMetrics | null): Metrics {
  return { sample_time: 10, hardware, latest_request: null, engine: {
    cache: { capacity_bytes: 2 * 1024 ** 3, resident_experts: 4, allocated_bytes: 1024 ** 2,
      prefill_hits: 0, prefill_misses: 0, decode_hits: 3, decode_misses: 7,
      h2d_bytes: 1024 ** 2, transfer_seconds: 0.5, dequant_seconds: 0.7 },
    context: { used_tokens: 12, max_context: 2048, kv_allocated_bytes: 1024 ** 2 }, hybrid,
  } };
}
function about(): About {
  return { version: '0.1.0', model: { id: 'fixture', source_repo: 'fixture/repo', revision: null,
    sha256: null, adapter: 'olmoe', weight_format: 'gguf', quantization: 'Q4_K_M',
    compute_dtype: 'float16', max_context: 2048, vocab_size: 50000 },
    runtime: { device: 'cuda:0', prefill_chunk_tokens: 128, active_requests: 1, cpu_threads: 8 },
    expert_cache: { capacity_gib: 2, storage: 'packed', policy: 'per_layer_lru' },
    capabilities: { chat: true, streaming: true }, hardware, base_url: 'http://127.0.0.1:8082/v1',
    sampling_defaults: { temperature: 0.6, top_p: 0.95, top_k: 20, max_tokens: 256 },
  };
}
function snapshot(changes: Partial<MonitorSnapshot> = {}): MonitorSnapshot {
  return { status: { state: 'idle', ready: true, request_id: null, queue_length: 0, queue_capacity: 4 },
    metrics: metrics(), about: about(), samples: [], requests: [], error: null, lastUpdated: 10,
    ...changes };
}
const stripTags = (text: string) => text.replace(/<[^>]*>/g, '');
function metricValue(html: string, label: string): string {
  const escaped = label.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const match = html.match(new RegExp(`<h3>${escaped}</h3><div class="metric-value">(.*?)</div>`));
  expect(match, `metric ${label} exists`).not.toBeNull();
  return stripTags(match![1]);
}
function setting(html: string, label: string): string {
  const match = html.match(new RegExp(`<dt>${label}</dt><dd[^>]*>(.*?)</dd>`));
  expect(match, `setting ${label} exists`).not.toBeNull();
  return stripTags(match![1]);
}

describe('hybrid monitoring renders actual compute separately from hardware utilization', () => {
  it('accepts legacy metrics without inventing CPU expert work', () => {
    const html = renderToStaticMarkup(createElement(MonitorPage, { monitor: snapshot() }));
    expect(metricValue(html, 'CPU 使用率')).toBe('95%');
    expect(html).toContain('後端尚未提供 CPU 專家計算指標。');
    expect(html).toContain('使用率不等於專家計算量');
    expect(html).not.toContain('<h3>CPU 專家計算耗時</h3>');
    expect(metricValue(html, 'Decode 命中率')).toBe('30%');
  });
  it('keeps routing snapshot and cache-acquire counts distinct', () => {
    const hybrid: HybridMetrics = { mode: 'hybrid', route_hits: 6, route_misses: 2,
      cpu_assigned_groups: 2, cpu_finished_groups: 1, gpu_assigned_groups: 6, gpu_finished_groups: 6,
      cpu_kernel_seconds: 0.25, layer_wall_seconds: 0.9, cpu_workspace_peak_bytes: 1024 ** 2,
      buffers: { activation_d2h_bytes: 2 * 1024 ** 2, result_h2d_bytes: 3 * 1024 ** 2 },
      overlap_enabled: false, hybrid_layers: 1, gpu_only_layers: 2, bypass_layers: 0 };
    const html = renderToStaticMarkup(createElement(MonitorPage, { monitor: snapshot({ metrics: metrics(hybrid) }) }));
    expect(metricValue(html, 'Decode 命中率')).toBe('30%');
    expect(metricValue(html, '路由快照：命中 / 未命中')).toBe('6 / 2');
    expect(metricValue(html, 'CPU 專家群組：完成 / 分配')).toBe('1 / 2');
    expect(metricValue(html, 'GPU 專家群組：完成 / 分配')).toBe('6 / 6');
    expect(metricValue(html, 'CPU 專家計算耗時')).toBe('0.25 s');
    expect(metricValue(html, '混合層總耗時')).toBe('0.9 s');
    expect(metricValue(html, 'Activation D2H')).toBe('2 MiB');
    expect(metricValue(html, 'CPU 結果 H2D')).toBe('3 MiB');
    expect(metricValue(html, 'CPU 工作區峰值')).toBe('1 MiB');
    expect(html).toContain('GPU 快取 acquire 訪問；與路由快照分開');
  });
  it('labels asynchronous scheduling as mode without claiming measured overlap', () => {
    const html = renderToStaticMarkup(createElement(MonitorPage, {
      monitor: snapshot({ metrics: metrics({ mode: 'hybrid', overlap_enabled: true }) }),
    }));
    expect(stripTags(html)).toContain('非同步排程：已啟用。這是執行模式；實際 CPU／GPU 重疊耗時尚未提供。');
    expect(metricValue(html, 'CPU 專家計算耗時')).toBe('N/A');
    expect(metricValue(html, 'CPU 專家群組：完成 / 分配')).toBe('N/A / N/A');
  });
  it('reports an inactive CPU backend even when CPU utilization is high', () => {
    const html = renderToStaticMarkup(createElement(MonitorPage, {
      monitor: snapshot({ metrics: metrics({ mode: 'gpu_only', cpu_backend: null,
        cpu_assigned_groups: 0, cpu_finished_groups: 0, cpu_kernel_seconds: 0 }) }),
    }));
    expect(stripTags(html)).toContain('CPU 專家後端未啟用。');
    expect(metricValue(html, 'CPU 專家群組：完成 / 分配')).toBe('0 / 0');
    expect(metricValue(html, 'CPU 專家計算耗時')).toBe('0 s');
  });
});

describe('CPU About settings reflect actual backend metadata', () => {
  it('accepts legacy About responses with unknown topology and backend', () => {
    const html = renderToStaticMarkup(createElement(AboutPage, { monitor: snapshot() }));
    expect(setting(html, 'CPU 專家後端')).toBe('未提供');
    expect(stripTags(html)).toContain('NUMA 與 processor groups 尚未提供');
    expect(setting(html, 'Torch intra-op threads')).toBe('8');
  });
  it('shows a disabled backend without presenting configured workers as active', () => {
    const data = about();
    data.expert_execution = { mode: 'gpu_only', overlap: false };
    data.cpu_backend = { enabled: false, implementation: 'ggml_quant', native_threads: 8 };
    const html = renderToStaticMarkup(createElement(AboutPage, { monitor: snapshot({ about: data }) }));
    expect(setting(html, 'CPU 專家後端')).toBe('未啟用');
    expect(setting(html, '原生 math workers')).toBe('未啟用');
    expect(setting(html, '專家執行模式')).toBe('僅 GPU');
  });
  it('does not mistake reference configuration native_threads for actual native workers', () => {
    const data = about();
    data.expert_execution = { mode: 'hybrid', hybrid_phases: ['decode'], miss_policy: 'fixed',
      fixed_cpu_miss_fraction: 0.5, overlap: false };
    data.cpu_backend = { enabled: true, implementation: 'reference_fp32', tile_rows: 64,
      math_policy: 'fp32_weights_activation_output', managed_scratch_scope: 'output_mid_tiles',
      scratch_excludes: ['torch_blas_internal'], native_threads: 8, scratch_mib: 64 };
    const html = renderToStaticMarkup(createElement(AboutPage, { monitor: snapshot({ about: data }) }));
    expect(setting(html, 'CPU 專家後端')).toBe('reference_fp32');
    expect(setting(html, '原生 math workers')).toBe('未啟用');
    expect(setting(html, 'Reference tile rows')).toBe('64');
    expect(setting(html, 'CPU 工作區預算')).toBe('64 MiB');
    expect(setting(html, '數值模式')).toBe('fp32_weights_activation_output');
    expect(setting(html, '管理的工作區範圍')).toBe('output_mid_tiles');
    expect(setting(html, '工作區預算未包含')).toBe('torch_blas_internal');
  });
  it('shows native backend and reported topology without inferring complete NUMA locality', () => {
    const data = about();
    data.cpu_backend = { enabled: true, backend: 'ggml_quant', math_policy: 'q8_k_activations_fp32_intermediate',
      native_threads: 8, isa: 'avx2+fma+f16c', placement: 'system', ggml_revision: 'revision-fixture',
      worker_affinities: [{ worker: 0, group: 1, mask: '0xffff' }, { worker: 1, group: 1, mask: '0xffff' }] };
    data.cpu_topology = { physical_cores: 36, logical_processors: 72,
      processor_groups: [{ group: 0, count: 36 }, { group: 1, count: 36 }],
      numa_nodes: [{ node: 0 }, { node: 1 }], process_groups: [0, 1], gpu_locality: null,
      numa_groups_complete: false, numa_query_relation: 1 };
    const html = renderToStaticMarkup(createElement(AboutPage, { monitor: snapshot({ about: data }) }));
    expect(setting(html, 'CPU 專家後端')).toBe('ggml_quant');
    expect(setting(html, '原生 math workers')).toBe('8');
    expect(setting(html, '實際 worker groups')).toBe('1');
    expect(setting(html, 'CPU ISA')).toBe('avx2+fma+f16c');
    expect(setting(html, 'ggml revision')).toBe('revision-fixture');
    expect(stripTags(html)).toContain('36 實體核心 · 72 邏輯核心 · 2 NUMA nodes · 2 processor groups');
    expect(stripTags(html)).toContain('GPU 近端 NUMA 尚未驗證');
    expect(stripTags(html)).toContain('NUMA 群組資訊不完整；尚未確認節點與 CPU 插槽、GPU 的對應。');
  });
});
