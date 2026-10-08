import { afterEach, describe, expect, it, vi } from 'vitest';
import { streamChat } from '../../src/api/sse';
const sampling = { temperature: .6, top_p: .95, top_k: 20, max_tokens: 256, seed: 42 };
const callbacks = { onResponse: vi.fn(), onContent: vi.fn(), onUsage: vi.fn(), onFinish: vi.fn() };
afterEach(() => { vi.unstubAllGlobals(); vi.clearAllMocks(); });
describe('outgoing chat contract', () => {
  it('sends full history, every sampling field, source and usage request', async () => {
    const wire = 'data: {"choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n';
    const fetchMock = vi.fn().mockResolvedValue(new Response(wire, { headers: { 'content-type': 'text/event-stream', 'x-request-id': 'request-a' } }));
    vi.stubGlobal('fetch', fetchMock);
    const messages = [{ role: 'user', content: 'one' }, { role: 'assistant', content: 'two' }, { role: 'user', content: 'three' }];
    await streamChat('deployed-model', messages, sampling, new AbortController().signal, callbacks);
    const [url, options] = fetchMock.mock.calls[0];
    expect(url).toBe('/v1/chat/completions');
    expect(options.headers['X-LayerFerry-Source']).toBe('web');
    expect(JSON.parse(options.body)).toEqual({ model: 'deployed-model', messages, ...sampling, stream: true, stream_options: { include_usage: true } });
    expect(callbacks.onResponse).toHaveBeenCalledWith('request-a');
  });
  it('omits random seed and surfaces contextual HTTP errors', async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify({ error: { message: 'Input + output budget exceeds context' } }), { status: 400, headers: { 'content-type': 'application/json' } }));
    vi.stubGlobal('fetch', fetchMock);
    await expect(streamChat('deployed-model', [{ role: 'user', content: 'text' }], { ...sampling, seed: null }, new AbortController().signal, callbacks)).rejects.toThrow('exceeds context');
    expect(JSON.parse(fetchMock.mock.calls[0][1].body)).not.toHaveProperty('seed');
    expect(callbacks.onResponse).not.toHaveBeenCalled();
  });
});
