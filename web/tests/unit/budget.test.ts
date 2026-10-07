import { afterEach, describe, expect, it, vi } from 'vitest';
import { overflowMessage, requestTokenBudget } from '../../src/api/budget';

const value = { model: 'deployed-model', tokenizer: 'model_chat_template', prompt_tokens: 50, max_tokens: 8, max_context: 64, total_tokens: 58, remaining_tokens: 6, excess_tokens: 0, fits: true };
afterEach(() => vi.unstubAllGlobals());
describe('exact token budget contract', () => {
  it('asks the server for full history and output reserve without requesting generation', async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify(value), { headers: { 'content-type': 'application/json' } }));
    vi.stubGlobal('fetch', fetchMock);
    const messages = [{ role: 'user', content: 'one' }, { role: 'assistant', content: 'two' }, { role: 'user', content: 'three' }];
    expect(await requestTokenBudget('deployed-model', messages, 8)).toEqual(value);
    expect(fetchMock.mock.calls[0][0]).toBe('/api/token-budget');
    expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toEqual({ model: 'deployed-model', messages, max_tokens: 8 });
  });
  it.each([null, { ...value, max_context: 0 }, { ...value, prompt_tokens: -1 }, { ...value, max_tokens: 9 }, { ...value, remaining_tokens: 99 }, { ...value, fits: false }])('rejects inconsistent counters rather than displaying a false fit', async invalid => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify(invalid))));
    await expect(requestTokenBudget('deployed-model', [{ role: 'user', content: 'text' }], 8)).rejects.toThrow('無效');
  });
  it('surfaces unavailable tokenizer or model errors', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify({ error: { message: 'Model not ready' } }), { status: 503 })));
    await expect(requestTokenBudget('deployed-model', [], 8)).rejects.toThrow('not ready');
  });
  it('explains input, output, context and excess for recoverable overflows', () => {
    expect(overflowMessage({ ...value, prompt_tokens: 60, total_tokens: 68, remaining_tokens: 0, excess_tokens: 4, fits: false })).toContain('多 4');
  });
});
