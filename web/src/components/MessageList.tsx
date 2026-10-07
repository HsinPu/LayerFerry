import { useEffect, useRef } from 'react';
import Markdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import type { Conversation } from '../types';
import { CopyButton, number, seconds } from './common';
import { isGenerating, phaseLabel } from '../hooks/generation';
export function MessageList({ conversation, busy }: { conversation?: Conversation; busy: boolean }) {
  const region = useRef<HTMLDivElement>(null);
  const follow = useRef(true);
  useEffect(() => {
    if (follow.current && region.current) region.current.scrollTop = region.current.scrollHeight;
  }, [conversation?.messages, conversation?.id]);
  useEffect(() => { follow.current = true; if (region.current) region.current.scrollTop = region.current.scrollHeight; }, [conversation?.id]);
  return <div ref={region} className="message-list" role="log" aria-label="對話內容" aria-live="off" aria-busy={busy} onScroll={event => { const el = event.currentTarget; follow.current = el.scrollHeight - el.scrollTop - el.clientHeight < 100; }}>
    {!conversation?.messages.length ? <div className="welcome"><div className="welcome-mark" aria-hidden="true">LF</div><span className="eyebrow">LOCAL INFERENCE</span><h2>把問題交給本機模型</h2><p>文字對話在你的電腦上生成。<br />從一個問題、一段程式碼，或文字附件開始。</p><div className="welcome-details"><span>串流回覆</span><span>瀏覽器本機保存</span><span>即時效能監控</span></div></div> : conversation.messages.map(message => <article key={message.id} className={`message ${message.role}`} aria-label={message.role === 'user' ? '使用者訊息' : '模型回答'}><div className="message-avatar" aria-hidden="true">{message.role === 'user' ? '你' : 'LF'}</div><div className="message-body"><div className="message-heading"><strong>{message.role === 'user' ? '你' : 'LayerFerry'}</strong>{message.role === 'assistant' && message.content && <CopyButton text={message.content} label="複製回答" />}</div>{message.role === 'user' ? <div className="user-text">{message.content}</div> : <div className="markdown"><Markdown remarkPlugins={[remarkGfm]} skipHtml components={{ a: ({ children, ...props }) => <a {...props} target="_blank" rel="noopener noreferrer">{children}</a>, pre: ({ children }) => <pre tabIndex={0}>{children}</pre> }}>{message.content}</Markdown>{!message.content && <span className="muted">{message.phase ? phaseLabel[message.phase] : '等待內容'}{message.phase && isGenerating(message.phase) ? '…' : ''}</span>}</div>}{message.role === 'assistant' && <div className="message-meta">{message.phase && !isGenerating(message.phase) && <span>{phaseLabel[message.phase]}{message.phase === 'stopped' || message.phase === 'error' ? ' · 回答可能不完整' : ''}</span>}{message.usage && <span>{number(message.usage.completion_tokens, 0)} tokens</span>}{message.decodeTokensPerSecond != null && <span>{number(message.decodeTokensPerSecond, 2)} tok/s</span>}{message.durationSeconds !== undefined && <span>分頁耗時 {seconds(message.durationSeconds)}</span>}{message.finishReason === 'length' && <span>已達輸出上限</span>}</div>}</div></article>)}
  </div>;
}
