import { describe, expect, it } from 'vitest';
import { backupJson, generationPrefix, MAX_BACKUP_BYTES, parseBackup, withoutTurn } from '../../src/hooks/conversations';
import { draftMessages, requestMessages } from '../../src/hooks/generation';
import type { Conversation } from '../../src/types';

const chat: Conversation = { id: 'c', title: 'Example', created: 1, updated: 2, messages: [
  { id: 'u1', role: 'user', content: 'one', created: 1 },
  { id: 'a1', role: 'assistant', content: 'answer', created: 1, phase: 'completed', usage: { prompt_tokens: 1, completion_tokens: 2, total_tokens: 3 } },
  { id: 'u2', role: 'user', content: 'two', created: 2 },
  { id: 'a2', role: 'assistant', content: 'partial', created: 2, phase: 'stopped' },
] };
describe('conversation history and retry', () => {
  it('edits or regenerates a turn with its preceding history and no stale future answer', () => {
    expect(generationPrefix(chat, 'u1', 'edited')).toEqual([{ ...chat.messages[0], content: 'edited', contextExcluded: false }]);
    expect(generationPrefix(chat, 'u2').map(row => row.id)).toEqual(['u1', 'a1', 'u2']);
    expect(chat.messages).toHaveLength(4);
  });
  it('removes a question and its answer without removing unrelated turns', () => {
    expect(withoutTurn(chat, 'u1').map(row => row.id)).toEqual(['u2', 'a2']);
    expect(() => withoutTurn(chat, 'missing')).toThrow();
    expect(() => generationPrefix(chat, 'u1', ' ')).toThrow();
  });
  it('excludes rejected legacy prompts and explicit excluded turns from the next request', () => {
    const rejected = [{ role: 'user', content: 'huge'.repeat(5000) }, { role: 'assistant', content: '', phase: 'error' as const }, { role: 'user', content: 'Hi' }];
    expect(requestMessages(rejected)).toEqual([{ role: 'user', content: 'Hi' }]);
    expect(requestMessages([{ ...chat.messages[0], contextExcluded: true }, ...chat.messages.slice(1)])).toEqual([{ role: 'user', content: 'two' }, { role: 'assistant', content: 'partial' }]);
  });
  it('retains accepted prompts with a midstream error but excludes their failed answer', () => {
    expect(requestMessages([{ role: 'user', content: 'first' }, { role: 'assistant', content: 'partial', phase: 'error', requestId: 'accepted' }, { role: 'user', content: 'next' }])).toEqual([{ role: 'user', content: 'first\n\nnext' }]);
  });
  it('counts a pending empty turn using the template and merges consecutive questions consistently', () => {
    expect(draftMessages(chat.messages, '')).toEqual([...requestMessages(chat.messages), { role: 'user', content: '' }]);
    expect(draftMessages([{ role: 'user', content: 'first' }], 'second')).toEqual([{ role: 'user', content: 'first\n\nsecond' }]);
  });
});
describe('portable JSON backup', () => {
  it('round trips content and metadata into independent copies without colliding IDs', () => {
    const first = parseBackup(backupJson([chat]))[0];
    const second = parseBackup(backupJson([chat]))[0];
    expect(first.id).not.toBe(chat.id); expect(first.id).not.toBe(second.id);
    expect(first.messages.map(row => row.content)).toEqual(chat.messages.map(row => row.content));
    expect(first.messages[1].usage).toEqual(chat.messages[1].usage);
    expect(first.messages[0].id).not.toBe(chat.messages[0].id);
  });
  it('restores interrupted streams as stopped and retains context exclusions', () => {
    const running = { ...chat, messages: [{ ...chat.messages[0], contextExcluded: true }, { ...chat.messages[1], phase: 'decode' as const }] };
    const restored = parseBackup(backupJson([running]))[0];
    expect(restored.messages[1].phase).toBe('stopped'); expect(restored.messages[0].contextExcluded).toBe(true);
  });
  it.each(['{}', '{', JSON.stringify({ format: 'layerferry.conversations', version: 2, conversations: [chat] })])('rejects unsupported or malformed files (%s)', text => {
    expect(() => parseBackup(text)).toThrow();
  });
  it('rejects the entire import if any conversation, ID or counter is malformed', () => {
    expect(() => parseBackup(backupJson([chat, chat]))).toThrow('重複');
    expect(() => parseBackup(backupJson([{ ...chat, messages: [chat.messages[0], chat.messages[0]] }]))).toThrow('重複');
    expect(() => parseBackup(backupJson([{ ...chat, messages: [{ ...chat.messages[1], usage: { prompt_tokens: 1, completion_tokens: 2, total_tokens: 99 } }] }]))).toThrow('不一致');
  });
  it('bounds backup file size before parsing', () => {
    expect(() => parseBackup(' '.repeat(MAX_BACKUP_BYTES + 1))).toThrow('10 MiB');
  });
});
