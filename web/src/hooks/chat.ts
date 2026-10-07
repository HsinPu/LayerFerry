import { useCallback, useEffect, useReducer, useRef } from 'react';
import { streamChat } from '../api/sse';
import { generationReducer, initialGeneration, isGenerating, requestMessages, validateSampling } from './generation';
import type { useConversations } from './storage';
import type { MonitorSnapshot, Phase } from '../types';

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
  const send = async (text: string) => {
    if (controller.current || !storage.selected || !text.trim()) return;
    const conversation = storage.selected;
    const samplingError = validateSampling(storage.preferences.sampling);
    if (samplingError) throw new Error(samplingError);
    if (!monitor.about?.model.id) throw new Error('尚未取得模型設定，請確認引擎連線。');
    if (!monitor.status?.ready) throw new Error('模型尚未就緒，請在監控頁確認載入狀態。');
    const started = performance.now();
    const abort = new AbortController(); controller.current = abort;
    const messageId = crypto.randomUUID();
    const user = { id: crypto.randomUUID(), role: 'user' as const, content: text, created: Date.now() };
    const assistant = { id: messageId, role: 'assistant' as const, content: '', created: Date.now(), phase: 'requesting' as const };
    storage.append(conversation.id, [user, assistant]);
    active.current = { conversationId: conversation.id, messageId, requestId: null };
    dispatch({ type: 'start' });
    try {
      await streamChat(monitor.about.model.id, requestMessages([...conversation.messages, user]), storage.preferences.sampling, abort.signal, {
        onResponse: requestId => {
          if (active.current) active.current.requestId = requestId;
          dispatch({ type: 'response', requestId });
          storage.patchMessage(conversation.id, messageId, { phase: 'prefill', ...(requestId ? { requestId } : {}) });
        },
        onContent: content => {
          dispatch({ type: 'content' });
          storage.patchMessage(conversation.id, messageId, message => ({ content: message.content + content, phase: 'decode' }));
        },
        onUsage: usage => storage.patchMessage(conversation.id, messageId, { usage }),
        onFinish: finishReason => storage.patchMessage(conversation.id, messageId, { finishReason }),
      });
      dispatch({ type: 'complete' });
      storage.patchMessage(conversation.id, messageId, { phase: 'completed', durationSeconds: (performance.now() - started) / 1000 });
    } catch (error) {
      const stopped = abort.signal.aborted;
      dispatch(stopped ? { type: 'stop' } : { type: 'error', error: error instanceof Error ? error.message : '請求失敗' });
      storage.patchMessage(conversation.id, messageId, { phase: stopped ? 'stopped' : 'error', durationSeconds: (performance.now() - started) / 1000 });
    } finally { controller.current = null; }
  };
  return { generation, busy, send, stop };
}
