import type { Conversation, Message, Phase } from '../types';
import { isGenerating } from './generation';

export const MAX_BACKUP_BYTES = 10 * 1024 * 1024;
const phases: Phase[] = ['idle', 'requesting', 'queued', 'prefill', 'decode', 'completed', 'stopped', 'error'];

export function generationPrefix(chat: Conversation, userId: string, editedText?: string): Message[] {
  const index = chat.messages.findIndex(message => message.id === userId && message.role === 'user');
  if (index < 0) throw new Error('找不到要重試的使用者訊息');
  const content = editedText ?? chat.messages[index].content;
  if (!content.trim()) throw new Error('訊息不能留空');
  return [...chat.messages.slice(0, index), { ...chat.messages[index], content, contextExcluded: false }];
}

export function withoutTurn(chat: Conversation, userId: string): Message[] {
  const index = chat.messages.findIndex(message => message.id === userId && message.role === 'user');
  if (index < 0) throw new Error('找不到要移除的訊息');
  const end = chat.messages[index + 1]?.role === 'assistant' ? index + 2 : index + 1;
  return [...chat.messages.slice(0, index), ...chat.messages.slice(end)];
}

export function backupJson(chats: Conversation[]): string {
  return JSON.stringify({ format: 'layerferry.conversations', version: 1,
    exportedAt: new Date().toISOString(), conversations: chats }, null, 2);
}

function record(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === 'object' && !Array.isArray(value);
}
function timestamp(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0;
}
function validId(value: unknown): value is string {
  return typeof value === 'string' && value.length > 0 && value.length <= 200;
}
export function parseMessage(value: unknown): Message {
  if (!record(value) || !validId(value.id) || typeof value.role !== 'string' || !['user', 'assistant'].includes(value.role) ||
      typeof value.content !== 'string' || !timestamp(value.created)) throw new Error('備份包含無效訊息');
  const message: Message = { id: value.id, role: value.role as Message['role'], content: value.content, created: value.created };
  if (value.phase !== undefined) {
    if (!phases.includes(value.phase as Phase)) throw new Error('備份的訊息狀態無效');
    message.phase = isGenerating(value.phase as Phase) ? 'stopped' : value.phase as Phase;
  }
  for (const key of ['requestId', 'finishReason', 'error'] as const) {
    if (value[key] !== undefined) {
      if (typeof value[key] !== 'string') throw new Error('備份的訊息資訊無效');
      message[key] = value[key];
    }
  }
  if (value.contextExcluded !== undefined) {
    if (typeof value.contextExcluded !== 'boolean') throw new Error('備份的 context 設定無效');
    message.contextExcluded = value.contextExcluded;
  }
  if (value.durationSeconds !== undefined) {
    if (!timestamp(value.durationSeconds)) throw new Error('備份的耗時無效');
    message.durationSeconds = value.durationSeconds;
  }
  if (value.decodeTokensPerSecond !== undefined) {
    if (value.decodeTokensPerSecond !== null && !timestamp(value.decodeTokensPerSecond)) throw new Error('備份的速度無效');
    message.decodeTokensPerSecond = value.decodeTokensPerSecond;
  }
  if (value.usage !== undefined) {
    if (!record(value.usage) || ['prompt_tokens', 'completion_tokens', 'total_tokens'].some(key =>
        typeof value.usage === 'object' && (!Number.isSafeInteger((value.usage as Record<string, unknown>)[key]) || Number((value.usage as Record<string, unknown>)[key]) < 0))) throw new Error('備份的 token 用量無效');
    const usage = value.usage as unknown as Message['usage'];
    if (usage!.prompt_tokens + usage!.completion_tokens !== usage!.total_tokens) throw new Error('備份的 token 用量不一致');
    message.usage = { prompt_tokens: usage!.prompt_tokens, completion_tokens: usage!.completion_tokens, total_tokens: usage!.total_tokens };
  }
  return message;
}

export function conversationMetadata(value: unknown): Omit<Conversation, 'messages'> {
  if (!record(value) || !validId(value.id) || typeof value.title !== 'string' || !value.title.trim() || value.title.length > 120 ||
      !timestamp(value.created) || !timestamp(value.updated)) throw new Error('備份包含無效對話');
  return { id: value.id, title: value.title, created: value.created, updated: value.updated };
}

/** Validate the entire file before changing state. Imported IDs are fresh copies. */
export function parseBackup(text: string): Conversation[] {
  if (new TextEncoder().encode(text).byteLength > MAX_BACKUP_BYTES) throw new Error('JSON 備份上限為 10 MiB');
  let value: unknown;
  try { value = JSON.parse(text); } catch { throw new Error('無法讀取 JSON 備份'); }
  if (!record(value) || value.format !== 'layerferry.conversations' || value.version !== 1 || !Array.isArray(value.conversations)) throw new Error('不是支援的 LayerFerry v1 備份');
  if (!value.conversations.length) throw new Error('備份須包含至少一個對話');
  const ids = new Set<string>();
  return value.conversations.map(raw => {
    if (!record(raw) || !Array.isArray(raw.messages)) throw new Error('備份包含無效對話');
    const metadata = conversationMetadata(raw);
    if (ids.has(metadata.id)) throw new Error('備份包含重複對話 ID');
    ids.add(metadata.id);
    const messageIds = new Set<string>();
    const parsed = raw.messages.map(item => {
      const message = parseMessage(item);
      if (messageIds.has(message.id)) throw new Error('備份包含重複訊息 ID');
      messageIds.add(message.id);
      return { ...message, id: crypto.randomUUID() };
    });
    return { ...metadata, id: crypto.randomUUID(), messages: parsed };
  });
}
