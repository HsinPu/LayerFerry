import { describe, expect, it } from 'vitest';
import { consumeSSE, SSEParser } from '../../src/api/sse';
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
    const wire = `data: ${JSON.stringify({ choices: [{ delta: { role: 'assistant' } }] })}\n\ndata: ${JSON.stringify({ choices: [{ delta: { content: '你好🛶' } }] })}\r\n\r\ndata: ${JSON.stringify({ choices: [{ delta: {}, finish_reason: 'stop' }] })}\n\ndata: ${JSON.stringify({ choices: [], usage })}\n\ndata: [DONE]\n\n`;
    const data = new TextEncoder().encode(wire); const { value, handlers } = callbacks();
    await consumeSSE(stream(Array.from(data, byte => new Uint8Array([byte]))), handlers);
    expect(value).toEqual({ content: '你好🛶', finish: 'stop', usage });
  });
  it('rejects a truncated connection even after finish_reason', async () => {
    const data = new TextEncoder().encode('data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n');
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
