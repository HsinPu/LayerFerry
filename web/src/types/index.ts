export type Nullable = number | null;
export interface Sampling { temperature: number; top_p: number; top_k: number; max_tokens: number; seed: number | null }
export interface Usage { prompt_tokens: number; completion_tokens: number; total_tokens: number }
export type Phase = 'idle' | 'requesting' | 'queued' | 'prefill' | 'decode' | 'completed' | 'stopped' | 'error';
export interface Generation { phase: Phase; requestId: string | null; error: string | null }
export interface Message {
  id: string; role: 'user' | 'assistant'; content: string; created: number;
  usage?: Usage; phase?: Phase; requestId?: string; finishReason?: string; durationSeconds?: number;
  decodeTokensPerSecond?: number | null;
  contextExcluded?: boolean; error?: string;
}
export interface Conversation { id: string; title: string; created: number; updated: number; messages: Message[] }
export interface Preferences { sampling: Sampling; theme: 'light' | 'dark'; selectedId: string | null }
export interface EngineStatus { instance_id?: string; state: string; ready: boolean; request_id: string | null; queue_length: number; queue_capacity: number; error?: string | null }
export interface ExpertExecution {
  mode?: string | null; hybrid_phases?: string[]; miss_policy?: string;
  fixed_cpu_miss_fraction?: Nullable; overlap?: boolean;
}
export interface CPUBackendConfig {
  implementation?: string; native_threads?: Nullable; max_inflight_jobs?: Nullable;
  scratch_mib?: Nullable; placement?: string;
}
export interface CPUBackendDetails {
  enabled?: boolean;
  implementation?: string; backend?: string; math_policy?: string;
  native_threads?: Nullable; workers?: Nullable; tile_rows?: Nullable;
  max_inflight_jobs?: Nullable; scratch_bytes?: Nullable; peak_workspace_bytes?: Nullable;
  managed_scratch_scope?: string; scratch_excludes?: string[]; isa?: string;
  placement?: string; ggml_revision?: string; output_ownership?: string;
  supported_quantization_types?: string[]; quant_types?: string[];
  worker_affinities?: { worker?: number; group: number; mask: number | string }[];
}
export interface CPUBackendInfo extends CPUBackendDetails, CPUBackendConfig {
  metadata?: CPUBackendDetails | null; config?: CPUBackendConfig;
}
export interface CPUTopology {
  os?: string; build?: string; logical_processors?: Nullable; physical_cores?: Nullable;
  processor_groups?: { group: number; count: number }[] | null;
  numa_nodes?: { node: number; groups?: { group: number; mask: number | string }[] }[] | null;
  process_groups?: number[] | null; gpu_locality?: string | null;
  numa_groups_complete?: boolean; numa_query_relation?: number; placement_policy?: string;
  cpu_capability?: string; placement?: string; verified?: boolean; note?: string; errors?: string[];
}
export interface HybridMetrics {
  mode?: string; cpu_miss_fraction?: Nullable; overlap_enabled?: boolean;
  max_inflight_jobs?: Nullable; active_cpu_jobs?: Nullable;
  hybrid_layers?: Nullable; gpu_only_layers?: Nullable; bypass_layers?: Nullable;
  route_hits?: Nullable; route_misses?: Nullable;
  cpu_assigned_groups?: Nullable; gpu_assigned_groups?: Nullable;
  cpu_finished_groups?: Nullable; gpu_finished_groups?: Nullable;
  cpu_kernel_seconds?: Nullable; layer_wall_seconds?: Nullable;
  cancelled_layers?: Nullable; failed_layers?: Nullable;
  cpu_workspace_peak_bytes?: Nullable; cpu_backend?: CPUBackendInfo | null;
  buffers?: {
    activation_d2h_bytes?: Nullable; result_h2d_bytes?: Nullable;
    activation_d2h_seconds?: Nullable; result_h2d_seconds?: Nullable;
    input_wait_seconds?: Nullable; buffer_wait_seconds?: Nullable;
    pinned_allocated_bytes?: Nullable; gpu_workspace_allocated_bytes?: Nullable;
    ring_slots?: Nullable;
  } | null;
}
export interface Hardware {
  gpu: { name: string | null; utilization_percent: Nullable; memory_used_bytes: Nullable; memory_total_bytes: Nullable; temperature_c: Nullable; power_w: Nullable; pcie_tx_bytes_per_second: Nullable; pcie_rx_bytes_per_second: Nullable };
  cpu: { utilization_percent: Nullable; count: Nullable };
  ram: { used_bytes: Nullable; total_bytes: Nullable; available_bytes: Nullable };
  disk: { read_bytes_per_second: Nullable; write_bytes_per_second: Nullable };
}
export interface RequestSummary {
  sequence: number; id: string; source: string; status: string; created: number;
  prompt_tokens: Nullable; completion_tokens: Nullable; reused_tokens: number;
  queue_seconds: Nullable; total_seconds: Nullable; ttft_seconds: Nullable;
  prefill_tokens_per_second: Nullable; decode_tokens_per_second: Nullable; finish_reason: string | null; error: string | null;
  decode_hit_rate?: Nullable;
  cache?: { prefill_hits: Nullable; prefill_misses: Nullable; decode_hits: Nullable; decode_misses: Nullable; h2d_bytes: Nullable; transfer_seconds: Nullable; dequant_seconds: Nullable; prefill_requests: Nullable; decode_requests: Nullable; prefill_hit_rate: Nullable; decode_hit_rate: Nullable } | null;
}
export interface RequestPage { instance_id?: string; data: RequestSummary[]; next_cursor: number | null }
export interface Metrics {
  instance_id?: string;
  sample_time: number | null; hardware: Hardware;
  engine: {
    cache: { capacity_bytes: Nullable; resident_experts: Nullable; allocated_bytes: Nullable; prefill_hits: Nullable; prefill_misses: Nullable; decode_hits: Nullable; decode_misses: Nullable; h2d_bytes: Nullable; transfer_seconds: Nullable; dequant_seconds: Nullable; prefill_hit_rate?: Nullable; decode_hit_rate?: Nullable; prefill_requests?: Nullable; decode_requests?: Nullable };
    context: { used_tokens: Nullable; max_context: Nullable; kv_allocated_bytes: Nullable };
    latest_request?: RequestSummary | null;
    hybrid?: HybridMetrics | null;
  };
  latest_request: RequestSummary | null;
}
export interface About {
  instance_id?: string;
  version: string;
  model: { id: string; source_repo: string; revision: string | null; sha256: string | null; adapter: string; weight_format: string; quantization: string; compute_dtype: string; max_context: number; vocab_size: number };
  runtime: { device: string; prefill_chunk_tokens: number; active_requests: number; cpu_threads?: Nullable };
  expert_cache: { capacity_gib: number; storage: string; policy: string };
  capabilities: Record<string, boolean>;
  hardware: Hardware;
  base_url: string;
  sampling_defaults: Omit<Sampling, 'seed'>;
  expert_execution?: ExpertExecution | null;
  cpu_backend?: CPUBackendInfo | null;
  cpu_topology?: CPUTopology | null;
}
export interface MonitorSnapshot { instanceId?: string; status: EngineStatus | null; metrics: Metrics | null; requests: RequestSummary[]; about: About | null; error: string | null; lastUpdated: number | null; samples: Metrics[] }

export interface TokenBudget {
  model: string; tokenizer: string; prompt_tokens: number; max_tokens: number;
  max_context: number; total_tokens: number; remaining_tokens: number;
  excess_tokens: number; fits: boolean;
}
