import { overflowMessage } from '../api/budget';
import type { TokenBudget } from '../types';

export function ContextBudget({ value, loading, error, ready, busy }: { value: TokenBudget | null; loading: boolean; error: string | null; ready: boolean; busy: boolean }) {
  return <div className={`context-budget ${value && !value.fits ? 'over-limit' : ''}`} role="status" aria-live="polite" aria-label="Context 預算">
    {value ? <><div className="context-counts"><strong>Context {value.total_tokens.toLocaleString()} / {value.max_context.toLocaleString()}</strong><span>輸入 {value.prompt_tokens.toLocaleString()} · 預留輸出 {value.max_tokens.toLocaleString()} · 剩餘 {value.remaining_tokens.toLocaleString()} tokens</span></div><progress max={value.max_context} value={Math.min(value.total_tokens, value.max_context)} aria-label="Context 使用量" /><p>{value.fits ? '包含完整對話、附件與模型 chat template。' : overflowMessage(value)}</p></> : <p>{busy ? '生成中；下一次送出前會重新計算 Context。' : !ready ? '模型就緒後計算 Context。' : loading ? '正在計算實際 token 預算…' : error ?? '等待 Context 檢查。'}</p>}
  </div>;
}
