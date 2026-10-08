import { afterEach, describe, expect, it, vi } from 'vitest';
import { consumeSSE, SSEParser, streamChat } from '../../src/api/sse';
function stream(parts: Uint8Array[]) { return new ReadableStream<Uint8Array>({ start(controller) { parts.forEach(part => controller.enqueue(part)); controller.close(); } }); }
function callbacks() {
  const value = { content: '', usage: null as unknown, finish: '' };
  return { value, handlers: { onContent: (part: string) => { value.content += part; }, onUsage: (usage: unknown) => { value.usage = usage; }, onFinish: (reason: string) => { value.finish = reason; } } };
}
describe('SSE framing', () => {
  it('handles CRLF boundaries, comments and multiline data', () => {
    const events: string[] = []; const parser = new SSEParser(data => events.push(data));
    ['\uFEFF: hello\r', '\ndata: first\r', '\ndata: second\r\n\r', '\n'].forEach(part => parser.push(part));
    expect(events).toEqual(['first\nsecond']);
  });
  it('handles lone CR and ignores unterminated events', () => {
    const events: string[] = []; const parser = new SSEParser(data => events.push(data));
    parser.push('data: one\r\rdata: unfinished', true);
    expect(events).toEqual(['one']);
  });
});
describe('OpenAI stream', () => {
  it('decodes Chinese across every possible UTF-8 byte boundary and final usage', async () => {
    const usage = { prompt_tokens: 8, completion_tokens: 2, total_tokens: 10 };
    const wire = `data: ${JSON.stringify({ choices: [{ index: 0, delta: { role: 'assistant' } }] })}\n\ndata: ${JSON.stringify({ choices: [{ index: 0, delta: { content: '你好🛶' } }] })}\r\n\r\ndata: ${JSON.stringify({ choices: [{ index: 0, delta: {}, finish_reason: 'stop' }] })}\n\ndata: ${JSON.stringify({ choices: [], usage })}\n\ndata: [DONE]\n\n`;
    const data = new TextEncoder().encode(wire); const { value, handlers } = callbacks();
    await consumeSSE(stream(Array.from(data, byte => new Uint8Array([byte]))), handlers);
    expect(value).toEqual({ content: '你好🛶', finish: 'stop', usage });
  });
  it('rejects a truncated connection even after finish_reason', async () => {
    const data = new TextEncoder().encode('data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}\n\ndata: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n');
    await expect(consumeSSE(stream([data]), callbacks().handlers)).rejects.toThrow('連線已中斷');
  });
  it('surfaces engine error envelopes', async () => {
    const data = new TextEncoder().encode('data: {"error":{"message":"GPU failure"}}\n\n');
    await expect(consumeSSE(stream([data]), callbacks().handlers)).rejects.toThrow('GPU failure');
  });
  it('rejects malformed JSON and invalid UTF8', async () => {
    await expect(consumeSSE(stream([new TextEncoder().encode('data: {no}\n\n')]), callbacks().handlers)).rejects.toThrow('串流事件格式錯誤');
    await expect(consumeSSE(stream([new Uint8Array([0xff])]), callbacks().handlers)).rejects.toThrow();
  });
  it('honors abort without producing completion', async () => {
    const controller = new AbortController(); controller.abort();
    await expect(consumeSSE(stream([]), callbacks().handlers, controller.signal)).rejects.toMatchObject({ name: 'AbortError' });
  });
});

afterEach(() => { vi.unstubAllGlobals(); });
describe('stream acceptance before replacing history', () => {
  const sampling = { temperature: 0.6, top_p: 0.95, top_k: 20, max_tokens: 8, seed: null };
  it.each([
    ['text/html', '<html>Proxy error</html>'],
    ['application/json', '{}'],
    ['text/event-streaming', 'data: {}\n\n'],
    ['text/event-stream', null],
    ['text/event-stream', ''],
    ['text/event-stream', 'data: invalid JSON\n\n'],
    ['text/event-stream', 'data: null\n\n'],
    ['text/event-stream', 'data: {"choices":"invalid"}\n\n'],
    ['text/event-stream', 'data: {"error":{"message":"Generation failed"}}\n\n'],
    ['text/event-stream', 'data: [DONE]\n\n'],
    ['text/event-stream', 'data: {"choices":[],"usage":{"prompt_tokens":9,"completion_tokens":0,"total_tokens":9}}\n\ndata: [DONE]\n\n'],
    ['text/event-stream', 'data: {"choices":[{"index":0,"delta":{"role":"user"}}]}\n\ndata: [DONE]\n\n'],
    ['text/event-stream', 'data: {"choices":[{"index":0,"delta":{"role":"system"}}]}\n\ndata: [DONE]\n\n'],
    ['text/event-stream', 'data: {"choices":[{"index":1,"delta":{"role":"assistant"}}]}\n\ndata: [DONE]\n\n'],
    ['text/event-stream', 'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\ndata: [DONE]\n\n'],
    ['text/event-stream', 'data: {"choices":[{"index":0,"delta":{"role":"assistant"}},{"index":1,"delta":{"role":"assistant"}}]}\n\ndata: [DONE]\n\n'],
    ['text/event-stream', 'data: {"choices":[{"index":0,"delta":{}}]}\n\ndata: [DONE]\n\n'],
    ['text/event-stream', 'data: {"choices":[{"index":0,"delta":{"content":"Missing assistant role"}}]}\n\ndata: [DONE]\n\n'],
    ['text/event-stream', 'data: {"choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":"unexpected"}]}\n\ndata: [DONE]\n\n'],
    ['text/event-stream', 'data: {"choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[]}}]}\n\ndata: [DONE]\n\n'],
    ['text/event-stream', 'data: {"choices":[{"index":0,"delta":{"role":"assistant"}}],"usage":false}\n\ndata: [DONE]\n\n'],
  ])('does not accept HTTP 200 with an invalid stream (%s, %s)', async (contentType, body) => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response(body, { headers: { 'Content-Type': contentType } })));
    const onResponse = vi.fn(); const handlers = callbacks().handlers;
    await expect(streamChat('model', [{ role: 'user', content: 'question' }], sampling, new AbortController().signal, { ...handlers, onResponse })).rejects.toThrow();
    expect(onResponse).not.toHaveBeenCalled();
  });
  it('accepts a valid first event once, before delivering content and usage', async () => {
    const wire = 'data: {"choices":[{"index":0,"delta":{"role":"assistant","content":null}}]}\n\n' +
      'data: {"choices":[{"index":0,"delta":{"content":"answer"}}]}\n\n' +
      'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n' +
      'data: {"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}\n\n' +
      'data: [DONE]\n\n';
    vi.stubGlobal('fetch', vi.fn(async () => new Response(wire, { headers: { 'Content-Type': 'text/event-stream; charset=utf-8', 'x-request-id': 'accepted' } })));
    const order: string[] = []; const onResponse = vi.fn(() => { order.push('accepted'); });
    await streamChat('model', [{ role: 'user', content: 'question' }], sampling, new AbortController().signal, {
      onResponse, onContent: () => { order.push('content'); }, onFinish: () => { order.push('finish'); }, onUsage: () => { order.push('usage'); },
    });
    expect(onResponse).toHaveBeenCalledExactlyOnceWith('accepted');
    expect(order).toEqual(['accepted', 'content', 'finish', 'usage']);
  });
  it.each([
    'data: {"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":0,"total_tokens":1}}\n\n',
    'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\ndata: {"choices":[{"index":0,"delta":{"content":"After finish"}}]}\n\n',
    'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\ndata: {"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":0,"total_tokens":1}}\n\ndata: {"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":0,"total_tokens":1}}\n\n',
  ])('rejects out-of-order events after a valid role (%s)', async tail => {
    const wire = 'data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}\n\n' + tail + 'data: [DONE]\n\n';
    const handlers = callbacks().handlers;
    const onAccepted = vi.fn();
    await expect(consumeSSE(stream([new TextEncoder().encode(wire)]), { ...handlers, onAccepted })).rejects.toThrow('串流事件格式錯誤');
    expect(onAccepted).toHaveBeenCalledOnce();
  });
  it('keeps accepted partial content and rejects an interrupted stream', async () => {
    const wire = 'data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}\n\n' +
      'data: {"choices":[{"index":0,"delta":{"content":"Partial answer"}}]}\n\n';
    const { value, handlers } = callbacks(); const onAccepted = vi.fn();
    await expect(consumeSSE(stream([new TextEncoder().encode(wire)]), { ...handlers, onAccepted })).rejects.toThrow('連線已中斷');
    expect(value.content).toBe('Partial answer'); expect(onAccepted).toHaveBeenCalledOnce();
  });
});
