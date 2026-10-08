import { useEffect, useState } from 'react';
import { requestTokenBudget } from '../api/budget';
import type { TokenBudget } from '../types';

export function useTokenBudget(model: string | undefined, messages: { role: string; content: string }[], maxTokens: number, enabled: boolean, serviceKey: string) {
  const key = JSON.stringify([serviceKey, model, messages, maxTokens]);
  const [snapshot, setSnapshot] = useState<{ key: string; value: TokenBudget | null; error: string | null }>({ key: '', value: null, error: null });
  useEffect(() => {
    if (!enabled || !model || !Number.isSafeInteger(maxTokens) || maxTokens < 1) return;
    const controller = new AbortController();
    const timer = setTimeout(() => {
      void requestTokenBudget(model, messages, maxTokens, controller.signal).then(value => {
        if (!controller.signal.aborted) setSnapshot({ key, value, error: null });
      }).catch(error => {
        if (!controller.signal.aborted) setSnapshot({ key, value: null, error: error instanceof Error ? error.message : '無法計算 Context' });
      });
    }, 300);
    return () => { clearTimeout(timer); controller.abort(); };
  }, [key, enabled]);
  if (!enabled) return { value: null, loading: false, error: null };
  if (!Number.isSafeInteger(maxTokens) || maxTokens < 1) return { value: null, loading: false, error: '請設定有效的輸出 token 上限' };
  return snapshot.key === key ? { value: snapshot.value, error: snapshot.error, loading: false } : { value: null, error: null, loading: true };
}
