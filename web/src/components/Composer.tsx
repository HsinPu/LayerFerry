import { useRef } from 'react';
import { Icon } from './common';
import { phaseLabel, validateAttachment } from '../hooks/generation';
import { composeDraft } from '../hooks/drafts';
import type { ChatDraft, DraftUpdate } from '../hooks/drafts';
import type { Generation } from '../types';
export function Composer({ draft, busy, generation, ready, onSend, onStop, onDraftChange }: { draft: ChatDraft; busy: boolean; generation: Generation; ready: boolean; onSend: (text: string) => Promise<void>; onStop: () => void; onDraftChange: (action: DraftUpdate) => void }) {
  const { text, attachment, error, reading } = draft;
  const input = useRef<HTMLInputElement>(null);
  const textarea = useRef<HTMLTextAreaElement>(null);
  const sending = useRef(false);
  async function send() {
    if (!ready || busy || reading || sending.current || (!text.trim() && !attachment)) return;
    sending.current = true;
    const savedText = text, savedAttachment = attachment;
    try {
      const promise = onSend(composeDraft(draft));
      onDraftChange(current => ({ ...current, text: '', attachment: null, error: null }));
      await promise;
    } catch (reason) {
      onDraftChange(current => ({ ...current, text: savedText, attachment: savedAttachment, error: reason instanceof Error ? reason.message : '送出失敗' }));
    } finally { sending.current = false; textarea.current?.focus(); }
  }
  async function attach(file?: File) {
    if (!file || busy || reading) return;
    onDraftChange(current => ({ ...current, error: null }));
    const validation = validateAttachment(file);
    if (validation) { onDraftChange(current => ({ ...current, error: validation })); return; }
    onDraftChange(current => ({ ...current, reading: true }));
    try {
      const data = await file.arrayBuffer(); const fileText = new TextDecoder('utf-8', { fatal: true }).decode(data);
      if (fileText.includes('\0')) throw new Error('附件包含二進位內容，請選擇 UTF-8 文字檔案');
      onDraftChange(current => ({ ...current, attachment: { name: file.name, text: fileText } }));
    } catch (reason) {
      onDraftChange(current => ({ ...current, error: reason instanceof TypeError ? '附件必須是 UTF-8 文字檔案' : reason instanceof Error ? reason.message : '無法讀取附件' }));
    } finally { onDraftChange(current => ({ ...current, reading: false })); if (input.current) input.current.value = ''; }
  }
  return <div className="composer-wrap">{(error || generation.error) && <p className="notice error" role="alert">{error ?? generation.error}</p>}<form className="composer" onSubmit={event => { event.preventDefault(); void send(); }}>{attachment && <div className="attachment-chip"><Icon name="attach" size={14} /><span>{attachment.name}</span><button type="button" onClick={() => onDraftChange(current => ({ ...current, attachment: null }))} disabled={busy || reading} aria-label="移除文字附件">×</button></div>}<label className="sr-only" htmlFor="prompt">輸入訊息</label><textarea id="prompt" ref={textarea} value={text} onChange={event => { const value = event.target.value; onDraftChange(current => ({ ...current, text: value })); }} placeholder={ready ? '輸入訊息…' : '等待模型就緒…'} rows={3} disabled={busy || reading} onKeyDown={event => { if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) { event.preventDefault(); void send(); } }} /><div className="composer-actions"><div className="composer-tools"><button type="button" className="icon-button" aria-label="加入文字附件（上限 1 MiB）" title="加入 UTF-8 文字附件，最大 1 MiB" onClick={() => input.current?.click()} disabled={busy || reading}><Icon name="attach" /></button><input type="file" className="sr-only" ref={input} tabIndex={-1} disabled={busy || reading} accept="text/*,.md,.json,.jsonl,.yaml,.yml,.toml,.py,.js,.ts,.tsx,.csv,.log,.sql,.rs,.cpp,.c,.h,.ps1" onChange={event => void attach(event.target.files?.[0])} /><span className="composer-hint">{reading ? '讀取附件…' : 'Enter 送出 · Shift+Enter 換行'}</span></div>{busy ? <button type="button" className="stop-button" onClick={onStop}><Icon name="stop" size={16} />停止生成</button> : <button type="submit" className="send-button" disabled={!ready || reading || (!text.trim() && !attachment)} aria-label="送出訊息"><Icon name="arrow" /></button>}</div></form><div className="composer-footer"><span role="status">{busy ? phaseLabel[generation.phase] : '答案可能有誤，請核對重要資訊。'}</span><span>文字附件 ≤ 1 MiB</span></div></div>;
}
