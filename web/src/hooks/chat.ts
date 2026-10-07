import { useCallback, useEffect, useReducer, useRef } from 'react';
import { streamChat } from '../api/sse';
import { overflowMessage, requestTokenBudget } from '../api/budget';
import { generationReducer, initialGeneration, isGenerating, requestMessages, validateSampling } from './generation';
import { generationPrefix } from './conversations';
import type { useConversations } from './storage';
import type { Conversation, Message, MonitorSnapshot, Phase } from '../types';

export function useChat(storage: ReturnType<typeof useConversations>, monitor: MonitorSnapshot) {
  const [generation, dispatch] = useReducer(generationReducer, initialGeneration);
  const controller = useRef<AbortController | null>(null);
  const active = useRef<{ conversationId: string; messageId: string; requestId: string | null; metric?: number | null } | null>(null);
  const busy = isGenerating(generation.phase);
  useEffect(() => () => controller.current?.abort(), []);
  useEffect(() => { dispatch({ type: 'reset' }); }, [storage.selected?.id]);
  useEffect(() => {
    const tracked = active.current;
    if (!tracked?.requestId) return;
    const row = monitor.requests.find(request => request.id === tracked.requestId);
    if (row && row.decode_tokens_per_second !== tracked.metric) {
      tracked.metric = row.decode_tokens_per_second;
      storage.patchMessage(tracked.conversationId, tracked.messageId, { decodeTokensPerSecond: row.decode_tokens_per_second });
    }
    if (!busy) return;
    if (row?.status === 'queued') dispatch({ type: 'backend', phase: 'queued' });
    const status = monitor.status;
    if (status?.request_id === tracked.requestId && ['prefill', 'decode'].includes(status.state.toLowerCase())) dispatch({ type: 'backend', phase: status.state.toLowerCase() as Phase });
  }, [monitor.requests, monitor.status, busy, storage.patchMessage]);
  const stop = useCallback(() => { controller.current?.abort(); }, []);

  const run = async (conversation: Conversation, prefix: Message[], retry: boolean) => {
    if (controller.current) throw new Error('請等待目前請求完成');
    const sampling = { ...storage.preferences.sampling };
    const samplingError = validateSampling(sampling);
    if (samplingError) throw new Error(samplingError);
    if (!monitor.about?.model.id || !monitor.status?.ready) throw new Error('模型尚未就緒，請確認引擎連線。');
    const model = monitor.about.model.id;
    const messages = requestMessages(prefix);
    const started = performance.now();
    const abort = new AbortController(); controller.current = abort;
    active.current = null;
    dispatch({ type: 'start' });
    const user = prefix[prefix.length - 1];
    const assistant: Message = { id: crypto.randomUUID(), role: 'assistant', content: '', created: Date.now(), phase: 'requesting' };
    let changed = false;
    let accepted = false;
    const commit = () => {
      if (changed) return;
      storage.replaceMessages(conversation.id, [...prefix, assistant]);
      active.current = { conversationId: conversation.id, messageId: assistant.id, requestId: null };
      changed = true;
    };
    try {
      const budget = await requestTokenBudget(model, messages, sampling.max_tokens, abort.signal);
      if (!budget.fits) throw new Error(overflowMessage(budget));
      abort.signal.throwIfAborted();
      if (!retry) commit();
      await streamChat(model, messages, sampling, abort.signal, {
        onResponse: requestId => {
          accepted = true; commit();
          if (active.current) active.current.requestId = requestId;
          storage.patchMessage(conversation.id, user.id, { contextExcluded: false });
          dispatch({ type: 'response', requestId });
          storage.patchMessage(conversation.id, assistant.id, { phase: 'prefill', ...(requestId ? { requestId } : {}) });
        },
        onContent: content => {
          dispatch({ type: 'content' });
          storage.patchMessage(conversation.id, assistant.id, message => ({ content: message.content + content, phase: 'decode' }));
        },
        onUsage: usage => storage.patchMessage(conversation.id, assistant.id, { usage }),
        onFinish: finishReason => storage.patchMessage(conversation.id, assistant.id, { finishReason }),
      });
      dispatch({ type: 'complete' });
      storage.patchMessage(conversation.id, assistant.id, { phase: 'completed', durationSeconds: (performance.now() - started) / 1000 });
    } catch (error) {
      const stopped = abort.signal.aborted;
      const message = error instanceof Error ? error.message : '請求失敗';
      dispatch(stopped ? { type: 'stop' } : { type: 'error', error: message });
      if (changed) {
        if (!accepted) storage.patchMessage(conversation.id, user.id, { contextExcluded: true });
        storage.patchMessage(conversation.id, assistant.id, { phase: stopped ? 'stopped' : 'error', error: stopped ? undefined : message, durationSeconds: (performance.now() - started) / 1000 });
      } else {
        throw new Error(stopped ? '已停止送出，原訊息仍保留。' : message);
      }
    } finally { controller.current = null; }
  };
  const send = async (text: string) => {
    if (!storage.selected || !text.trim()) throw new Error('請輸入訊息');
    const user: Message = { id: crypto.randomUUID(), role: 'user', content: text, created: Date.now() };
    const conversation = storage.selected;
    await run(conversation, [...conversation.messages, user], false);
  };
  const retry = async (userId: string, editedText?: string) => {
    if (!storage.selected) throw new Error('找不到對話');
    await run(storage.selected, generationPrefix(storage.selected, userId, editedText), true);
  };
  return { generation, busy, send, stop, retry };
}
