import { describe, expect, it } from 'vitest';
import { generationReducer, initialGeneration, requestMessages, validateAttachment, validateSampling } from '../../src/hooks/generation';
import { mergeRequests } from '../../src/hooks/monitor';
import { bytes, ratio } from '../../src/components/common';
import type { RequestSummary } from '../../src/types';
describe('generation state', () => {
  it('moves through server phases then preserves terminal stop', () => {
    let state = generationReducer(initialGeneration, { type: 'start' });
    state = generationReducer(state, { type: 'response', requestId: 'request-1' });
    state = generationReducer(state, { type: 'backend', phase: 'queued' });
    expect(state.phase).toBe('queued');
    state = generationReducer(state, { type: 'content' }); expect(state.phase).toBe('decode');
    expect(generationReducer(state, { type: 'backend', phase: 'prefill' })).toBe(state);
    state = generationReducer(state, { type: 'stop' });
    expect(generationReducer(state, { type: 'content' })).toBe(state);
    expect(generationReducer(state, { type: 'complete' })).toBe(state);
  });
  it('starts a new request after an error', () => {
    const started = generationReducer(initialGeneration, { type: 'start' });
    const error = generationReducer(started, { type: 'error', error: 'context exceeded' });
    expect(error.error).toBe('context exceeded');
    expect(generationReducer(error, { type: 'start' })).toEqual({ phase: 'requesting', requestId: null, error: null });
  });
  it('omits blank and failed assistant messages from API history', () => {
    expect(requestMessages([{ role: 'user', content: 'hello' }, { role: 'assistant', content: ' ', phase: 'stopped' }, { role: 'assistant', content: 'partial', phase: 'error', requestId: 'accepted' }])).toEqual([{ role: 'user', content: 'hello' }]);
  });
  it('merges consecutive user turns after a failed request without inventing an answer', () => {
    expect(requestMessages([{ role: 'user', content: 'first' }, { role: 'assistant', content: 'partial', phase: 'error', requestId: 'accepted' }, { role: 'user', content: 'second' }])).toEqual([{ role: 'user', content: 'first\n\nsecond' }]);
  });
});
describe('validation and telemetry', () => {
  it('keeps small native workspace and pinned allocations distinguishable from zero', () => {
    expect(bytes(48560)).toBe('47.4 KiB');
    expect(bytes(24576)).toBe('24 KiB');
    expect(bytes(0)).toBe('0 bytes');
    expect(bytes(1)).toBe('1 bytes');
    expect(bytes(1024 - 1)).toBe('1,023 bytes');
    expect(bytes(1024)).toBe('1 KiB');
    expect(bytes(1024 ** 2)).toBe('1 MiB');
    expect(bytes(1024 ** 3)).toBe('1 GiB');
  });
  it('keeps unavailable byte counters separate from real allocations', () => {
    expect(bytes(null)).toBe('N/A');
    expect(bytes(undefined)).toBe('N/A');
    expect(bytes(NaN)).toBe('N/A');
    expect(bytes(Infinity)).toBe('N/A');
  });
  it('enforces UTF8 text attachment size and type', () => {
    expect(validateAttachment({ name: 'test.md', type: '', size: 1024 ** 2 })).toBeNull();
    expect(validateAttachment({ name: 'test.md', type: 'text/plain', size: 1024 ** 2 + 1 })).toContain('1 MiB');
    expect(validateAttachment({ name: 'image.png', type: 'image/png', size: 1024 })).not.toBeNull();
  });
  it('validates actual request sampling values', () => {
    const settings = { temperature: .6, top_p: .95, top_k: 20, max_tokens: 256, seed: null };
    expect(validateSampling(settings)).toBeNull();
    expect(validateSampling({ ...settings, max_tokens: NaN })).not.toBeNull();
    expect(validateSampling({ ...settings, top_p: 0 })).not.toBeNull();
    expect(validateSampling({ ...settings, seed: .5 })).not.toBeNull();
  });
  it('does not convert missing counters or no visits into zero hit rate', () => {
    expect(ratio(null, 2)).toBeNull(); expect(ratio(0, 0)).toBeNull(); expect(ratio(0, 2)).toBe(0); expect(ratio(8, 2)).toBe(.8);
  });
  it('updates existing requests, sorts newest first and retains bounded summaries', () => {
    const row = (id: string, sequence: number, status: string) => ({ id, sequence, status }) as RequestSummary;
    expect(mergeRequests([row('a', 1, 'running'), row('b', 2, 'completed')], [row('a', 1, 'completed'), row('c', 3, 'queued')], 2)).toEqual([row('c', 3, 'queued'), row('b', 2, 'completed')]);
    expect(mergeRequests([row('a', 1, 'running')], [row('a', 1, 'completed')])[0].status).toBe('completed');
  });
});
