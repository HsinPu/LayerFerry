import { ApiError, errorMessage } from './client';
import type { TokenBudget } from '../types';

export async function requestTokenBudget(model: string, messages: { role: string; content: string }[], maxTokens: number, signal?: AbortSignal): Promise<TokenBudget> {
  const timeout = AbortSignal.timeout(10000);
  const response = await fetch('/api/token-budget', {
    method: 'POST', signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
    headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
    body: JSON.stringify({ model, messages, max_tokens: maxTokens }),
  });
  let result: unknown;
  try { result = await response.json(); } catch { throw new ApiError('無法讀取 token 預算'); }
  if (!response.ok) throw new ApiError(errorMessage(result, `Context 檢查失敗 (${response.status})`), response.status);
  if (!result || typeof result !== 'object' || Array.isArray(result)) throw new ApiError('引擎回傳的 token 預算無效');
  const budget = result as TokenBudget;
  if (budget.model !== model || typeof budget.fits !== 'boolean' ||
      ['prompt_tokens', 'max_tokens', 'max_context', 'remaining_tokens', 'excess_tokens', 'total_tokens'].some(key =>
        !Number.isSafeInteger(budget[key as keyof TokenBudget]) || Number(budget[key as keyof TokenBudget]) < 0) ||
      budget.max_context < 1 || budget.max_tokens < 1 || budget.max_tokens !== maxTokens || budget.total_tokens !== budget.prompt_tokens + maxTokens ||
      budget.fits !== (budget.total_tokens <= budget.max_context) ||
      budget.remaining_tokens !== Math.max(0, budget.max_context - budget.total_tokens) ||
      budget.excess_tokens !== Math.max(0, budget.total_tokens - budget.max_context)) throw new ApiError('引擎回傳的 token 預算無效');
  return budget;
}
export function overflowMessage(budget: TokenBudget): string {
  return `Context 超限：輸入 ${budget.prompt_tokens.toLocaleString()} + 預留輸出 ${budget.max_tokens.toLocaleString()}，超過上限 ${budget.max_context.toLocaleString()}（多 ${budget.excess_tokens.toLocaleString()} tokens）。請縮短訊息、排除舊對話或降低輸出上限。`;
}
