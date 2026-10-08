import { useCallback, useEffect, useRef, useState } from 'react';
import type { useConversations } from '../hooks/storage';
import type { useChat } from '../hooks/chat';
import type { MonitorSnapshot } from '../types';
import { SamplingPanel } from '../components/SamplingPanel';
import { MessageList } from '../components/MessageList';
import { Composer } from '../components/Composer';
import { ContextBudget } from '../components/ContextBudget';
import { Icon } from '../components/common';
import { exportJson, exportMarkdown } from '../hooks/storage';
import { draftMessages } from '../hooks/generation';
import { readBackup } from '../hooks/backups';
import { useTokenBudget } from '../hooks/budget';
import { composeDraft } from '../hooks/drafts';
import type { DraftUpdate, useConversationDrafts } from '../hooks/drafts';

function ConversationDialog({ kind, title, onClose, onSave }: { kind: 'rename' | 'delete'; title: string; onClose: () => void; onSave: (title: string) => void }) {
  const ref = useRef<HTMLDialogElement>(null);
  const [name, setName] = useState(title);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { const dialog = ref.current; dialog?.showModal(); return () => dialog?.close(); }, []);
  return <dialog ref={ref} className="conversation-dialog" aria-label={kind === 'rename' ? '重新命名對話' : '刪除對話'} onCancel={event => { event.preventDefault(); onClose(); }}>
    <form onSubmit={event => { event.preventDefault(); try { onSave(name); onClose(); } catch (reason) { setError(reason instanceof Error ? reason.message : '操作失敗'); } }}>
      <h2>{kind === 'rename' ? '重新命名對話' : '刪除對話'}</h2>
      {kind === 'rename' ? <label>對話名稱<input value={name} onChange={event => setName(event.target.value)} maxLength={120} required autoFocus /></label> : <p>刪除「{title}」及其中所有訊息？需要保留的內容請先備份。</p>}
      {error && <p role="alert" className="notice error">{error}</p>}
      <div className="dialog-actions"><button className="text-button" type="button" onClick={onClose}>取消</button><button className={kind === 'delete' ? 'danger-button' : 'send-button'} type="submit">{kind === 'rename' ? '儲存名稱' : '確認刪除'}</button></div>
    </form>
  </dialog>;
}

export function ChatPage({ storage, chat, monitor, drafts }: { storage: ReturnType<typeof useConversations>; chat: ReturnType<typeof useChat>; monitor: MonitorSnapshot; drafts: ReturnType<typeof useConversationDrafts> }) {
  const draft = drafts.get(storage.selected?.id);
  const [dialog, setDialog] = useState<'rename' | 'delete' | null>(null);
  const [importing, setImporting] = useState(false);
  const [importError, setImportError] = useState<string | null>(null);
  const [importNotice, setImportNotice] = useState<string | null>(null);
  const [backupError, setBackupError] = useState<string | null>(null);
  const [backupNotice, setBackupNotice] = useState<string | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  useEffect(() => { setDialog(null); }, [storage.selected?.id]);
  const conversationId = storage.selected?.id;
  const onDraftChange = useCallback((action: DraftUpdate) => { if (conversationId) drafts.update(conversationId, action); }, [conversationId, drafts.update]);
  const ready = storage.ready && !!monitor.status?.ready && !!monitor.about?.model.id;
  const disabled = chat.busy || importing;
  // Model metadata also invalidates previews from services without instance IDs.
  const budgetServiceKey = JSON.stringify([monitor.instanceId, monitor.about?.model]);
  const budget = useTokenBudget(monitor.about?.model.id, draftMessages(storage.selected?.messages ?? [], composeDraft(draft)), storage.preferences.sampling.max_tokens, ready && !chat.busy, budgetServiceKey);
  async function importFile(file?: File) {
    if (!file || disabled) return;
    setImporting(true); setImportError(null); setImportNotice(null);
    try {
      const restored = await readBackup(file);
      const count = storage.restore(restored);
      setImportNotice(`已新增匯入 ${count} 個對話，原有紀錄保留。`);
    } catch (reason) { setImportError(reason instanceof Error ? reason.message : '匯入失敗'); }
    finally { setImporting(false); if (fileInput.current) fileInput.current.value = ''; }
  }
  function backup() {
    setBackupError(null); setBackupNotice(null);
    try {
      const extension = exportJson(storage.conversations);
      setBackupNotice(extension === 'jsonl' ? '資料較多，已下載單一 JSONL 備份；還原時直接選擇此檔。' : '已下載 JSON 備份。');
    } catch (reason) { setBackupError(reason instanceof Error ? reason.message : '備份失敗，未下載檔案。'); }
  }
  return <div className="chat-layout"><aside className="conversation-sidebar">
    <button className="new-chat-button" disabled={disabled || !storage.ready} onClick={storage.add}><Icon name="plus" size={18} />新對話</button><h2>本機對話</h2>
    <nav aria-label="已保存對話" className="conversation-list">{[...storage.conversations].sort((a, b) => b.updated - a.updated).map(conversation => <button key={conversation.id} className={conversation.id === storage.selected?.id ? 'selected' : ''} aria-current={conversation.id === storage.selected?.id ? 'true' : undefined} disabled={disabled} onClick={() => storage.setPreferences(preferences => ({ ...preferences, selectedId: conversation.id }))}><span>{conversation.title}</span><small>{new Date(conversation.updated).toLocaleDateString('zh-TW', { month: 'short', day: 'numeric' })}</small></button>)}</nav>
    <div className="sidebar-footnote">對話保存在這個瀏覽器。<br />請匯出需要保留的內容。</div>
  </aside><section className="chat-main" aria-labelledby="chat-title">
    <header className="chat-heading"><div><h1 id="chat-title">{storage.selected?.title ?? '聊天'}</h1><span className="muted small">{monitor.about?.model.id ?? '讀取模型設定中'}</span></div><div className="chat-actions">
      <button className="text-button" onClick={() => setDialog('rename')} disabled={disabled || !storage.selected}>改名</button>
      <button className="text-button danger-text" onClick={() => setDialog('delete')} disabled={disabled || !storage.selected}>刪除對話</button>
      <button className="text-button" onClick={() => storage.selected && exportMarkdown(storage.selected)} disabled={disabled || !storage.selected?.messages.length}>匯出 Markdown</button>
      <button className="text-button" onClick={backup} disabled={disabled || !storage.ready}>JSON 備份</button>
      <button className="text-button" onClick={() => fileInput.current?.click()} disabled={disabled || !storage.ready}>{importing ? '匯入中…' : 'JSON 匯入'}</button>
      <input ref={fileInput} type="file" className="sr-only" tabIndex={-1} aria-label="匯入 JSON 備份" accept=".json,.jsonl,.ndjson,application/json,application/x-ndjson" onChange={event => void importFile(event.target.files?.[0])} />
    </div></header>
    {storage.storageError && <p className="notice warning" role="status">{storage.storageError}</p>}
    {importError && <p className="notice error" role="alert">{importError}</p>}{importNotice && <p className="notice" role="status">{importNotice}</p>}
    {backupError && <p className="notice error" role="alert">{backupError}</p>}{backupNotice && <p className="notice" role="status">{backupNotice}</p>}
    <MessageList conversation={storage.selected} busy={disabled} onRetry={chat.retry} onRemoveTurn={userId => storage.selected && storage.removeTurn(storage.selected.id, userId)} onExclude={(userId, contextExcluded) => storage.selected && storage.patchMessage(storage.selected.id, userId, { contextExcluded })} />
    <ContextBudget {...budget} ready={ready} busy={chat.busy} />
    <Composer key={storage.selected?.id} draft={draft} busy={chat.busy} generation={chat.generation} ready={ready && !importing && budget.value?.fits !== false} onSend={chat.send} onStop={chat.stop} onDraftChange={onDraftChange} />
  </section><SamplingPanel sampling={storage.preferences.sampling} onChange={sampling => storage.setPreferences(preferences => ({ ...preferences, sampling }))} disabled={disabled} reasoning={!!monitor.about?.capabilities.reasoning} />
    {dialog && storage.selected && <ConversationDialog kind={dialog} title={storage.selected.title} onClose={() => setDialog(null)} onSave={name => { if (dialog === 'rename') storage.rename(storage.selected!.id, name); else storage.remove(storage.selected!.id); }} />}
  </div>;
}
