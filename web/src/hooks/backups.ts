import type { Conversation } from '../types';
import { backupJson, conversationMetadata, MAX_BACKUP_BYTES, parseBackup, parseMessage } from './conversations';

const STREAM_FORMAT = 'layerferry.conversations.stream';
const encoder = new TextEncoder();
type Counts = { conversation_count: number; message_count: number };

function record(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === 'object' && !Array.isArray(value);
}
function counts(value: Record<string, unknown>): Counts {
  if (!Number.isSafeInteger(value.conversation_count) || Number(value.conversation_count) < 1 ||
      !Number.isSafeInteger(value.message_count) || Number(value.message_count) < 0) throw new Error('備份的紀錄總數無效');
  return { conversation_count: Number(value.conversation_count), message_count: Number(value.message_count) };
}
function line(value: unknown): string {
  const text = JSON.stringify(value);
  if (encoder.encode(text).byteLength > MAX_BACKUP_BYTES) throw new Error('單則備份紀錄超過 10 MiB，無法完整備份；請先縮小該則訊息。');
  return text + '\n';
}

/** Small collections retain v1 JSON. Large collections have one bounded-record JSONL file. */
export function createBackup(chats: Conversation[]): { blob: Blob; extension: 'json' | 'jsonl' } {
  if (!chats.length) throw new Error('沒有可備份的對話');
  const totals: Counts = { conversation_count: chats.length, message_count: chats.reduce((count, chat) => count + chat.messages.length, 0) };
  const parts: BlobPart[] = [line({ format: STREAM_FORMAT, version: 1, ...totals })];
  const ids = new Set<string>();
  for (const chat of chats) {
    const metadata = conversationMetadata(chat);
    if (ids.has(metadata.id)) throw new Error('備份包含重複對話 ID');
    ids.add(metadata.id);
    parts.push(line({ type: 'conversation', ...metadata, message_count: chat.messages.length }));
    const messageIds = new Set<string>();
    for (const message of chat.messages) {
      parseMessage(message);
      if (messageIds.has(message.id)) throw new Error('備份包含重複訊息 ID');
      messageIds.add(message.id);
      parts.push(line({ type: 'message', conversation_id: chat.id, message }));
    }
  }
  parts.push(line({ type: 'end', ...totals }));
  const streamed = new Blob(parts, { type: 'application/x-ndjson;charset=utf-8' });
  if (streamed.size <= MAX_BACKUP_BYTES) {
    const json = new Blob([backupJson(chats)], { type: 'application/json;charset=utf-8' });
    if (json.size <= MAX_BACKUP_BYTES) return { blob: json, extension: 'json' };
  }
  return { blob: streamed, extension: 'jsonl' };
}

async function* lines(file: Blob): AsyncGenerator<string> {
  const reader = file.stream().getReader();
  const decoder = new TextDecoder('utf-8', { fatal: true });
  let buffer = '';
  try {
    for (;;) {
      const chunk = await reader.read();
      buffer += chunk.done ? decoder.decode() : decoder.decode(chunk.value, { stream: true });
      let index: number;
      while ((index = buffer.indexOf('\n')) >= 0) {
        const text = buffer.slice(0, index); buffer = buffer.slice(index + 1);
        if (encoder.encode(text).byteLength > MAX_BACKUP_BYTES) throw new Error('單則備份紀錄超過 10 MiB');
        if (text.trim()) yield text;
      }
      if (buffer.length > MAX_BACKUP_BYTES) throw new Error('單則備份紀錄超過 10 MiB');
      if (chunk.done) break;
    }
    if (encoder.encode(buffer).byteLength > MAX_BACKUP_BYTES) throw new Error('單則備份紀錄超過 10 MiB');
    if (buffer.trim()) yield buffer;
  } finally { await reader.cancel().catch(() => undefined); reader.releaseLock(); }
}

async function parseStream(file: Blob): Promise<Conversation[]> {
  const chats: Conversation[] = [], ids = new Set<string>();
  let totals: Counts | undefined, ended = false, messageCount = 0, records = 0;
  let current: { chat: Conversation; sourceId: string; expected: number; messageIds: Set<string> } | undefined;
  const complete = () => { if (current && current.chat.messages.length !== current.expected) throw new Error('備份不完整：對話訊息數不符'); };
  for await (const text of lines(file)) {
    let value: unknown;
    try { value = JSON.parse(text); } catch { throw new Error('無法讀取 JSONL 備份紀錄'); }
    if (!record(value) || ended) throw new Error('JSONL 備份包含無效或多餘紀錄');
    if (!totals) {
      if (value.format !== STREAM_FORMAT || value.version !== 1) throw new Error('不是支援的 LayerFerry JSONL 備份');
      totals = counts(value);
    } else if (value.type === 'conversation') {
      complete();
      const metadata = conversationMetadata(value);
      if (ids.has(metadata.id)) throw new Error('備份包含重複對話 ID');
      if (!Number.isSafeInteger(value.message_count) || Number(value.message_count) < 0) throw new Error('備份的訊息總數無效');
      ids.add(metadata.id);
      const chat = { ...metadata, id: crypto.randomUUID(), messages: [] };
      current = { chat, sourceId: metadata.id, expected: Number(value.message_count), messageIds: new Set() };
      chats.push(chat);
      if (chats.length > totals.conversation_count) throw new Error('備份的對話總數不符');
    } else if (value.type === 'message') {
      if (!current || value.conversation_id !== current.sourceId) throw new Error('備份的訊息對話不符');
      const message = parseMessage(value.message);
      if (current.messageIds.has(message.id)) throw new Error('備份包含重複訊息 ID');
      current.messageIds.add(message.id);
      current.chat.messages.push({ ...message, id: crypto.randomUUID() }); messageCount++;
      if (current.chat.messages.length > current.expected || messageCount > totals.message_count) throw new Error('備份的訊息總數不符');
    } else if (value.type === 'end') {
      complete();
      const end = counts(value);
      if (chats.length !== totals.conversation_count || messageCount !== totals.message_count ||
          end.conversation_count !== totals.conversation_count || end.message_count !== totals.message_count) throw new Error('備份不完整：紀錄總數不符');
      ended = true;
    } else { throw new Error('JSONL 備份包含不支援的紀錄'); }
    if (++records % 1000 === 0) await new Promise<void>(resolve => setTimeout(resolve, 0));
  }
  if (!ended) throw new Error('備份不完整：缺少結尾紀錄');
  return chats;
}

/** Validate the complete file before callers append any restored conversations. */
export async function readBackup(file: Blob): Promise<Conversation[]> {
  const firstLine = new TextDecoder('utf-8', { fatal: true }).decode(await file.slice(0, 1024).arrayBuffer(), { stream: true }).split('\n', 1)[0];
  let header: unknown;
  try { header = JSON.parse(firstLine); } catch { /* v1 pretty JSON starts with an opening brace */ }
  if (record(header) && header.format === STREAM_FORMAT) return parseStream(file);
  if (file.size > MAX_BACKUP_BYTES) throw new Error('JSON 備份上限為 10 MiB；大型備份請使用 JSONL 檔案。');
  return parseBackup(new TextDecoder('utf-8', { fatal: true }).decode(await file.arrayBuffer()));
}
