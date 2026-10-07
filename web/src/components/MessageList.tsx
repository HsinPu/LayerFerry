import { useEffect, useRef, useState } from 'react';
import Markdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import type { Conversation } from '../types';
import { CopyButton, number, seconds } from './common';
import { isGenerating, phaseLabel, turnExcluded } from '../hooks/generation';

export function MessageList({ conversation, busy, onRetry, onRemoveTurn, onExclude }: {
  conversation?: Conversation; busy: boolean;
  onRetry: (userId: string, text?: string) => Promise<void>;
  onRemoveTurn: (userId: string) => void; onExclude: (userId: string, excluded: boolean) => void;
}) {
  const region = useRef<HTMLDivElement>(null);
  const follow = useRef(true);
  const [editing, setEditing] = useState<string | null>(null);
  const [editText, setEditText] = useState('');
  const [actionError, setActionError] = useState<string | null>(null);
  useEffect(() => {
    if (follow.current && region.current) region.current.scrollTop = region.current.scrollHeight;
  }, [conversation?.messages, conversation?.id]);
  useEffect(() => {
    follow.current = true; setEditing(null); setActionError(null);
    if (region.current) region.current.scrollTop = region.current.scrollHeight;
  }, [conversation?.id]);
  async function retry(userId: string, text?: string) {
    if (busy) return;
    const index = conversation?.messages.findIndex(message => message.id === userId) ?? -1;
    if (index < 0) return;
    if (text === undefined && index + 2 < (conversation?.messages.length ?? 0) && !window.confirm('重新送出這一輪會移除它之後的訊息。繼續嗎？')) return;
    setActionError(null);
    try { await onRetry(userId, text); setEditing(null); }
    catch (error) { setActionError(error instanceof Error ? error.message : '重試失敗'); }
  }
  return <div ref={region} className="message-list" role="log" aria-label="對話內容" aria-live="off" aria-busy={busy} onScroll={event => { const el = event.currentTarget; follow.current = el.scrollHeight - el.scrollTop - el.clientHeight < 100; }}>
    {actionError && <p className="notice error" role="alert">{actionError}</p>}
    {!conversation?.messages.length ? <div className="welcome"><div className="welcome-mark" aria-hidden="true">LF</div><span className="eyebrow">LOCAL INFERENCE</span><h2>把問題交給本機模型</h2><p>文字對話在你的電腦上生成。<br />從一個問題、一段程式碼，或文字附件開始。</p><div className="welcome-details"><span>串流回覆</span><span>瀏覽器本機保存</span><span>即時效能監控</span></div></div> : conversation.messages.map((message, index) => {
      const user = message.role === 'user' ? message : conversation.messages[index - 1];
      const excluded = user?.role === 'user' && turnExcluded(conversation.messages, message.role === 'user' ? index : index - 1);
      return <article key={message.id} className={`message ${message.role} ${excluded ? 'context-excluded' : ''}`} aria-label={message.role === 'user' ? '使用者訊息' : '模型回答'}>
        <div className="message-avatar" aria-hidden="true">{message.role === 'user' ? '你' : 'LF'}</div>
        <div className="message-body"><div className="message-heading"><strong>{message.role === 'user' ? '你' : 'LayerFerry'}</strong>{message.role === 'assistant' && message.content && <CopyButton text={message.content} label="複製回答" />}</div>
          {editing === message.id ? <form className="message-editor" onSubmit={event => { event.preventDefault(); void retry(message.id, editText); }}>
            <label htmlFor="edit-message">編輯訊息</label><textarea id="edit-message" value={editText} onChange={event => setEditText(event.target.value)} rows={5} disabled={busy} autoFocus />
            <p className="muted small">送出成功後，這一輪的回答與後續訊息會被新的回答取代。</p>
            <div className="message-actions"><button className="text-button" type="submit" disabled={busy || !editText.trim()}>儲存並重新送出</button><button className="text-button" type="button" disabled={busy} onClick={() => setEditing(null)}>取消編輯</button></div>
          </form> : message.role === 'user' ? <div className="user-text">{message.content}</div> : <div className="markdown"><Markdown remarkPlugins={[remarkGfm]} skipHtml components={{ a: ({ children, ...props }) => <a {...props} target="_blank" rel="noopener noreferrer">{children}</a>, pre: ({ children }) => <pre tabIndex={0}>{children}</pre> }}>{message.content}</Markdown>{!message.content && <span className="muted">{message.phase ? phaseLabel[message.phase] : '等待內容'}{message.phase && isGenerating(message.phase) ? '…' : ''}</span>}</div>}
          {excluded && <p className="context-excluded-note">這一輪未納入後續 Context；可編輯、重試或重新納入。</p>}
          {message.role === 'assistant' && <div className="message-meta">{message.phase && !isGenerating(message.phase) && <span>{phaseLabel[message.phase]}{message.phase === 'stopped' || message.phase === 'error' ? ' · 回答可能不完整' : ''}</span>}{message.usage && <span>{number(message.usage.completion_tokens, 0)} tokens</span>}{message.decodeTokensPerSecond != null && <span>{number(message.decodeTokensPerSecond, 2)} tok/s</span>}{message.durationSeconds !== undefined && <span>分頁耗時 {seconds(message.durationSeconds)}</span>}{message.finishReason === 'length' && <span>已達輸出上限</span>}</div>}
          {message.error && <p className="notice error">{message.error}</p>}
          {message.role === 'user' && editing !== message.id && <div className="message-actions">
            <button className="text-button" disabled={busy} onClick={() => { setEditing(message.id); setEditText(message.content); setActionError(null); }}>編輯</button>
            <button className="text-button" disabled={busy} onClick={() => void retry(message.id)}>重試</button>
            <button className="text-button" disabled={busy} onClick={() => onExclude(message.id, !excluded)}>{excluded ? '納入 Context' : '排除 Context'}</button>
            <button className="text-button danger-text" disabled={busy} onClick={() => { if (window.confirm('移除這則問題與對應回答？')) { onRemoveTurn(message.id); setActionError(null); } }}>移除此輪</button>
          </div>}
          {message.role === 'assistant' && user?.role === 'user' && <div className="message-actions"><button className="text-button" disabled={busy} onClick={() => void retry(user.id)}>重新生成</button></div>}
        </div>
      </article>;
    })}
  </div>;
}
