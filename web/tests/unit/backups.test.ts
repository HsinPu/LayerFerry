import { describe, expect, it, vi } from 'vitest';
import { createBackup, readBackup } from '../../src/hooks/backups';
import { backupJson, MAX_BACKUP_BYTES, parseBackup } from '../../src/hooks/conversations';
import type { Conversation } from '../../src/types';

const chat: Conversation = { id: 'chat', title: 'Example', created: 1, updated: 2, messages: [
  { id: 'user', role: 'user', content: '你好🛶', created: 1 },
  { id: 'assistant', role: 'assistant', content: 'Answer', created: 2, phase: 'decode',
    usage: { prompt_tokens: 1, completion_tokens: 2, total_tokens: 3 }, contextExcluded: false },
] };
const header = { format: 'layerferry.conversations.stream', version: 1, conversation_count: 1, message_count: 2 };
const streamRecords = () => [header, { type: 'conversation', id: chat.id, title: chat.title, created: 1, updated: 2, message_count: 2 },
  ...chat.messages.map(message => ({ type: 'message', conversation_id: chat.id, message })),
  { type: 'end', conversation_count: 1, message_count: 2 }];
const streamed = (records: unknown[]) => new Blob(records.map(record => JSON.stringify(record) + '\n'));

describe('restorable conversation backups', () => {
  it('retains v1 JSON for small collections and restores independent message metadata', async () => {
    const backup = createBackup([chat]); expect(backup.extension).toBe('json');
    const restored = await readBackup(backup.blob);
    expect(restored[0].id).not.toBe(chat.id); expect(restored[0].messages[0].id).not.toBe('user');
    expect(restored[0].messages[1]).toMatchObject({ content: 'Answer', phase: 'stopped', usage: chat.messages[1].usage, contextExcluded: false });
  });
  it('restores its own 501-conversation export and previously exported v1 collections', async () => {
    const chats = Array.from({ length: 501 }, (_, index) => ({ ...chat, id: 'chat-' + index, messages: [] }));
    expect(parseBackup(backupJson(chats))).toHaveLength(501);
    const restored = await readBackup(createBackup(chats).blob);
    expect(restored).toHaveLength(501); expect(new Set(restored.map(row => row.id)).size).toBe(501);
  });
  it('round trips more than 10000 messages without splitting their conversation', async () => {
    const many = { ...chat, messages: Array.from({ length: 10001 }, (_, index) => ({ ...chat.messages[0], id: 'message-' + index })) };
    const backup = createBackup([many]); const restored = await readBackup(backup.blob);
    expect(restored).toHaveLength(1); expect(restored[0].messages).toHaveLength(10001);
    expect(restored[0].messages.at(-1)?.content).toBe('你好🛶');
  });
  it('uses one JSONL file for collections over 10 MiB and restores all Unicode content', async () => {
    const content = '你好🛶'.repeat(600000);
    const large = { ...chat, messages: chat.messages.map(message => ({ ...message, content })) };
    const backup = createBackup([large]);
    expect(backup.extension).toBe('jsonl'); expect(backup.blob.size).toBeGreaterThan(MAX_BACKUP_BYTES);
    const restored = await readBackup(backup.blob);
    expect(restored[0].messages.map(message => message.content)).toEqual([content, content]);
    expect(restored[0].messages[1].phase).toBe('stopped');
  });
  it('handles UTF-8 split at every byte boundary in a streamed backup', async () => {
    const file = streamed(streamRecords()); const bytes = new Uint8Array(await file.arrayBuffer());
    vi.spyOn(file, 'stream').mockReturnValue(new ReadableStream({ start(controller) {
      for (const byte of bytes) controller.enqueue(new Uint8Array([byte])); controller.close();
    } }));
    const restored = await readBackup(file);
    expect(restored[0].messages[0].content).toBe('你好🛶');
  });
  it('does not fail when sniffing 1024 bytes cuts a v1 Chinese code point', async () => {
    const unicode = { ...chat, messages: [{ ...chat.messages[0], content: '你'.repeat(1000) }] };
    const restored = await readBackup(new Blob([backupJson([unicode])]));
    expect(restored[0].messages[0].content).toBe(unicode.messages[0].content);
  });
  it.each(['missing-end', 'wrong-count', 'duplicate-chat', 'duplicate-message', 'wrong-chat', 'extra-record', 'bad-role'])('rejects an entire damaged streamed backup (%s)', async scenario => {
    const records: Record<string, unknown>[] = streamRecords();
    if (scenario === 'missing-end') records.pop();
    if (scenario === 'wrong-count') records[0] = { ...header, message_count: 3 };
    if (scenario === 'duplicate-chat') records.splice(4, 0, records[1]);
    if (scenario === 'duplicate-message') records[3] = records[2];
    if (scenario === 'wrong-chat') records[2] = { ...records[2], conversation_id: 'missing' };
    if (scenario === 'extra-record') records.push(records[1]);
    if (scenario === 'bad-role') records[2] = { ...records[2], message: { ...chat.messages[0], role: ['user'] } };
    await expect(readBackup(streamed(records))).rejects.toThrow();
  });
  it('rejects invalid UTF-8 and oversized individual records', async () => {
    await expect(readBackup(new Blob([new Uint8Array([0xff])]))).rejects.toThrow();
    const oversized = { ...chat, messages: [{ ...chat.messages[0], content: 'x'.repeat(MAX_BACKUP_BYTES) }] };
    expect(() => createBackup([oversized])).toThrow('單則');
  });
  it('reports oversized legacy JSON instead of starting a partial restore', async () => {
    await expect(readBackup(new Blob([' '.repeat(MAX_BACKUP_BYTES + 1)]))).rejects.toThrow('JSONL');
  });
});
