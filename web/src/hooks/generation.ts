import type { Generation, Phase } from '../types';
export const initialGeneration: Generation = { phase: 'idle', requestId: null, error: null };
export type GenerationAction = { type: 'reset' } | { type: 'start' } | { type: 'response'; requestId: string | null } | { type: 'content' } | { type: 'backend'; phase: Phase } | { type: 'complete' } | { type: 'stop' } | { type: 'error'; error: string };
export const isGenerating = (phase: Phase) => ['requesting', 'queued', 'prefill', 'decode'].includes(phase);
export function generationReducer(state: Generation, action: GenerationAction): Generation {
  if (action.type === 'reset') return isGenerating(state.phase) ? state : initialGeneration;
  if (action.type === 'start') return { ...initialGeneration, phase: 'requesting' };
  if (!isGenerating(state.phase)) return state;
  switch (action.type) {
    case 'response': return { ...state, requestId: action.requestId, phase: 'prefill' };
    case 'content': return { ...state, phase: 'decode' };
    case 'backend': return state.phase === 'decode' && ['queued', 'prefill'].includes(action.phase) ? state : { ...state, phase: action.phase };
    case 'complete': return { ...state, phase: 'completed' };
    case 'stop': return { ...state, phase: 'stopped' };
    case 'error': return { ...state, phase: 'error', error: action.error };
  }
}
export const phaseLabel: Record<Phase, string> = { idle: '就緒', requesting: '送出中', queued: '排隊中', prefill: '預填充中', decode: '生成中', completed: '已完成', stopped: '已停止', error: '發生錯誤' };
export function requestMessages(messages: { role: string; content: string; phase?: Phase; requestId?: string; contextExcluded?: boolean }[]) {
  const history: { role: string; content: string }[] = [];
  let skipReply = false;
  for (let index = 0; index < messages.length; index++) {
    const message = messages[index];
    if (message.role === 'user') {
      skipReply = turnExcluded(messages, index);
      if (skipReply) continue;
    } else if (skipReply) { continue; }
    if (!message.content.trim() || (message.role === 'assistant' && message.phase === 'error')) continue;
    const previous = history[history.length - 1];
    if (previous?.role === message.role) previous.content += `\n\n${message.content}`;
    else history.push({ role: message.role, content: message.content });
  }
  return history;
}
export function turnExcluded(messages: Parameters<typeof requestMessages>[0], index: number): boolean {
  const message = messages[index], reply = messages[index + 1];
  // Old saved chats lack the explicit flag: pre-header errors never had a request ID.
  return message.contextExcluded === true || (message.contextExcluded === undefined && reply?.role === 'assistant' && reply.phase === 'error' && !reply.requestId);
}
export function draftMessages(messages: Parameters<typeof requestMessages>[0], text: string) {
  if (text.trim()) return requestMessages([...messages, { role: 'user', content: text }]);
  const history = requestMessages(messages);
  return history.at(-1)?.role === 'user' ? history : [...history, { role: 'user', content: '' }];
}
export function validateSampling(value: { temperature: number; top_p: number; top_k: number; max_tokens: number; seed: number | null }): string | null {
  if (!Number.isFinite(value.temperature) || value.temperature < 0 || value.temperature > 2) return 'Temperature 必須介於 0 與 2';
  if (!Number.isFinite(value.top_p) || value.top_p <= 0 || value.top_p > 1) return 'Top P 必須大於 0 且不超過 1';
  if (!Number.isInteger(value.top_k) || value.top_k < 0) return 'Top K 必須為非負整數';
  if (!Number.isInteger(value.max_tokens) || value.max_tokens < 1) return '輸出上限必須為正整數';
  if (value.seed !== null && !Number.isSafeInteger(value.seed)) return 'Seed 必須為安全範圍內的整數';
  return null;
}
export const MAX_ATTACHMENT_BYTES = 1024 * 1024;
export function validateAttachment(file: Pick<File, 'size' | 'name' | 'type'>): string | null {
  if (file.size > MAX_ATTACHMENT_BYTES) return '文字附件上限為 1 MiB';
  if (!(file.type.startsWith('text/') || /\.(txt|md|csv|json|jsonl|yaml|yml|toml|xml|log|py|js|ts|tsx|jsx|css|html|c|cpp|h|rs|sh|ps1|sql)$/i.test(file.name))) return '請選擇文字或原始碼檔案';
  return null;
}
