import { ApiError, errorMessage } from './client';
import type { Sampling, Usage } from '../types';

/** Incremental SSE parser; CR/LF boundaries and UTF-8 decoding are independent. */
export class SSEParser {
  private buffer = '';
  private data: string[] = [];
  constructor(private emit: (data: string) => void) {}
  push(text: string, final = false) {
    this.buffer += text;
    for (;;) {
      const index = this.buffer.search(/[\r\n]/);
      if (index < 0 || (!final && index === this.buffer.length - 1 && this.buffer[index] === '\r')) break;
      const line = this.buffer.slice(0, index);
      const width = this.buffer[index] === '\r' && this.buffer[index + 1] === '\n' ? 2 : 1;
      this.buffer = this.buffer.slice(index + width);
      this.line(line);
    }
    if (final && this.buffer) { this.line(this.buffer); this.buffer = ''; }
    // A truncated event has no blank line: do not invent a completed event.
  }
  private line(line: string) {
    if (line === '') {
      if (this.data.length) this.emit(this.data.join('\n'));
      this.data = [];
    } else if (line.startsWith('data:')) {
      const value = line.slice(5);
      this.data.push(value.startsWith(' ') ? value.slice(1) : value);
    }
  }
}
export interface StreamCallbacks {
  onResponse: (requestId: string | null) => void;
  onContent: (content: string) => void;
  onUsage: (usage: Usage) => void;
  onFinish: (reason: string) => void;
}
function record(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === 'object' && !Array.isArray(value);
}
function streamUsage(value: unknown): Usage | null {
  if (value == null) return null;
  if (!record(value) || !['prompt_tokens', 'completion_tokens', 'total_tokens'].every(key => Number.isSafeInteger(value[key]) && Number(value[key]) >= 0) ||
      Number(value.prompt_tokens) + Number(value.completion_tokens) !== value.total_tokens) throw new ApiError('串流事件格式錯誤');
  return { prompt_tokens: Number(value.prompt_tokens), completion_tokens: Number(value.completion_tokens), total_tokens: Number(value.total_tokens) };
}
export async function consumeSSE(body: ReadableStream<Uint8Array>, callbacks: Omit<StreamCallbacks, 'onResponse'> & { onAccepted?: () => void }, signal?: AbortSignal): Promise<void> {
  const reader = body.getReader();
  const decoder = new TextDecoder('utf-8', { fatal: true });
  let done = false;
  let accepted = false;
  let finished = false;
  let usageReceived = false;
  const parser = new SSEParser(data => {
    if (done) return;
    if (data === '[DONE]') {
      if (!accepted || !finished) throw new ApiError('連線已中斷，回答可能不完整。可以重新送出。');
      done = true; return;
    }
    let chunk: unknown;
    try { chunk = JSON.parse(data); } catch { throw new ApiError('串流事件格式錯誤'); }
    if (!record(chunk)) throw new ApiError('串流事件格式錯誤');
    if (chunk.error) throw new ApiError(errorMessage(chunk, '引擎在生成時發生錯誤'));
    if (!Array.isArray(chunk.choices)) throw new ApiError('串流事件格式錯誤');
    const usage = streamUsage(chunk.usage);
    if (!chunk.choices.length) {
      // Usage is terminal metadata; it cannot accept a new retry or start generation.
      if (!accepted || !finished || !usage || usageReceived) throw new ApiError('串流事件格式錯誤');
      usageReceived = true; callbacks.onUsage(usage); return;
    }
    if (chunk.choices.length !== 1 || finished || usage) throw new ApiError('串流事件格式錯誤');
    const choice: unknown = chunk.choices[0];
    if (!record(choice) || choice.index !== 0 || !record(choice.delta)) throw new ApiError('串流事件格式錯誤');
    const delta = choice.delta;
    if (Object.keys(delta).some(key => key !== 'role' && key !== 'content') ||
        (delta.role !== undefined && delta.role !== 'assistant') ||
        (delta.content != null && typeof delta.content !== 'string') ||
        (choice.finish_reason != null && choice.finish_reason !== 'stop' && choice.finish_reason !== 'length') ||
        (!accepted && delta.role !== 'assistant')) throw new ApiError('串流事件格式錯誤');
    // Validate the whole first assistant choice before it may replace saved history.
    if (!accepted) { accepted = true; callbacks.onAccepted?.(); }
    if (typeof delta.content === 'string') callbacks.onContent(delta.content);
    if (choice.finish_reason === 'stop' || choice.finish_reason === 'length') { finished = true; callbacks.onFinish(choice.finish_reason); }
  });
  try {
    while (!done) {
      signal?.throwIfAborted();
      const next = await reader.read();
      if (next.done) { parser.push(decoder.decode(), true); break; }
      parser.push(decoder.decode(next.value, { stream: true }));
    }
    signal?.throwIfAborted();
    if (!done) throw new ApiError('連線已中斷，回答可能不完整。可以重新送出。');
  } finally {
    await reader.cancel().catch(() => undefined);
    reader.releaseLock();
  }
}
export async function streamChat(model: string, messages: { role: string; content: string }[], sampling: Sampling, signal: AbortSignal, callbacks: StreamCallbacks) {
  const response = await fetch('/v1/chat/completions', {
    method: 'POST', signal,
    headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream', 'X-LayerFerry-Source': 'web' },
    body: JSON.stringify({ model, messages, temperature: sampling.temperature, top_p: sampling.top_p, top_k: sampling.top_k, max_tokens: sampling.max_tokens, ...(sampling.seed === null ? {} : { seed: sampling.seed }), stream: true, stream_options: { include_usage: true } }),
  });
  if (!response.ok) {
    let error: unknown;
    try { error = await response.json(); } catch { /* status provides fallback */ }
    throw new ApiError(errorMessage(error, `請求失敗 (HTTP ${response.status})`), response.status);
  }
  if (!response.body || response.headers.get('content-type')?.split(';', 1)[0].trim().toLowerCase() !== 'text/event-stream') {
    await response.body?.cancel().catch(() => undefined);
    throw new ApiError('伺服器沒有回傳 SSE 串流');
  }
  await consumeSSE(response.body, { ...callbacks, onAccepted: () => callbacks.onResponse(response.headers.get('x-request-id')) }, signal);
}
