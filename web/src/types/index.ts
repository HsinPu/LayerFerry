export type Nullable = number | null;
export interface Sampling { temperature: number; top_p: number; top_k: number; max_tokens: number; seed: number | null }
export interface Usage { prompt_tokens: number; completion_tokens: number; total_tokens: number }
export type Phase = 'idle' | 'requesting' | 'queued' | 'prefill' | 'decode' | 'completed' | 'stopped' | 'error';
export interface Generation { phase: Phase; requestId: string | null; error: string | null }
export interface Message {
  id: string; role: 'user' | 'assistant'; content: string; created: number;
  usage?: Usage; phase?: Phase; requestId?: string; finishReason?: string; durationSeconds?: number;
  decodeTokensPerSecond?: number | null;
}
export interface Conversation { id: string; title: string; created: number; updated: number; messages: Message[] }
export interface Preferences { sampling: Sampling; theme: 'light' | 'dark'; selectedId: string | null }
export interface EngineStatus { state: string; ready: boolean; request_id: string | null; queue_length: number; queue_capacity: number; error?: string | null }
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
export interface Metrics {
  sample_time: number | null; hardware: Hardware;
  engine: {
    cache: { capacity_bytes: Nullable; resident_experts: Nullable; allocated_bytes: Nullable; prefill_hits: Nullable; prefill_misses: Nullable; decode_hits: Nullable; decode_misses: Nullable; h2d_bytes: Nullable; transfer_seconds: Nullable; dequant_seconds: Nullable; prefill_hit_rate?: Nullable; decode_hit_rate?: Nullable; prefill_requests?: Nullable; decode_requests?: Nullable };
    context: { used_tokens: Nullable; max_context: Nullable; kv_allocated_bytes: Nullable };
    latest_request?: RequestSummary | null;
  };
  latest_request: RequestSummary | null;
}
export interface About {
  version: string;
  model: { id: string; source_repo: string; revision: string | null; sha256: string | null; adapter: string; weight_format: string; quantization: string; compute_dtype: string; max_context: number; vocab_size: number };
  runtime: { device: string; prefill_chunk_tokens: number; active_requests: number };
  expert_cache: { capacity_gib: number; storage: string; policy: string };
  capabilities: Record<string, boolean>;
  hardware: Hardware;
  base_url: string;
  sampling_defaults: Omit<Sampling, 'seed'>;
}
export interface MonitorSnapshot { status: EngineStatus | null; metrics: Metrics | null; requests: RequestSummary[]; about: About | null; error: string | null; lastUpdated: number | null; samples: Metrics[] }
