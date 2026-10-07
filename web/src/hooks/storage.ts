import { useCallback, useEffect, useRef, useState } from 'react';
import type { Conversation, Message, Preferences, Sampling } from '../types';
import { isGenerating } from './generation';
import { parseBackup, withoutTurn } from './conversations';
import { createBackup } from './backups';
import { SnapshotSaver } from './persistence';

export const defaultSampling: Sampling = { temperature: 0.6, top_p: 0.95, top_k: 20, max_tokens: 256, seed: null };
export function newConversation(): Conversation {
  const now = Date.now();
  return { id: crypto.randomUUID(), title: '新對話', created: now, updated: now, messages: [] };
}
function openDatabase(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open('layerferry', 1);
    request.onupgradeneeded = () => {
      request.result.createObjectStore('conversations', { keyPath: 'id' });
      request.result.createObjectStore('preferences');
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error ?? new Error('本機儲存無法開啟'));
    request.onblocked = () => reject(new Error('其他分頁阻擋本機儲存，請關閉後再試'));
  });
}
async function loadSaved(): Promise<{ conversations: Conversation[]; preferences: Preferences | undefined }> {
  const db = await openDatabase();
  try {
    return await new Promise((resolve, reject) => {
      const transaction = db.transaction(['conversations', 'preferences'], 'readonly');
      const chats = transaction.objectStore('conversations').getAll();
      const prefs = transaction.objectStore('preferences').get('current');
      transaction.oncomplete = () => resolve({ conversations: chats.result, preferences: prefs.result });
      transaction.onerror = () => reject(transaction.error);
      transaction.onabort = () => reject(transaction.error);
    });
  } finally { db.close(); }
}
async function persist(conversations: Conversation[], preferences: Preferences, deletedIds: string[]): Promise<void> {
  const db = await openDatabase();
  try {
    await new Promise<void>((resolve, reject) => {
      const transaction = db.transaction(['conversations', 'preferences'], 'readwrite');
      const store = transaction.objectStore('conversations');
      conversations.forEach(chat => store.put(chat));
      deletedIds.forEach(id => store.delete(id));
      transaction.objectStore('preferences').put(preferences, 'current');
      transaction.oncomplete = () => resolve();
      transaction.onerror = () => reject(transaction.error);
      transaction.onabort = () => reject(transaction.error);
    });
  } finally { db.close(); }
}
export function useConversations() {
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [preferences, setPreferences] = useState<Preferences>({ sampling: defaultSampling, theme: matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light', selectedId: null });
  const [ready, setReady] = useState(false);
  const deletedIds = useRef(new Set<string>());
  const [storageError, setStorageError] = useState<string | null>(null);
  const mounted = useRef(true);
  const saver = useRef<SnapshotSaver<{ conversations: Conversation[]; preferences: Preferences; removed: string[] }> | null>(null);
  saver.current ??= new SnapshotSaver(async snapshot => {
    await persist(snapshot.conversations, snapshot.preferences, snapshot.removed);
    snapshot.removed.forEach(id => deletedIds.current.delete(id));
  }, () => { if (mounted.current) setStorageError('本機保存失敗，請匯出對話備份。'); });
  useEffect(() => {
    let alive = true;
    loadSaved().then(saved => {
      if (!alive) return;
      const chats = saved.conversations.map(chat => ({ ...chat, messages: chat.messages.map(message => message.phase && isGenerating(message.phase) ? { ...message, phase: 'stopped' as const } : message) }));
      if (!chats.length) chats.push(newConversation());
      setConversations(chats);
      setPreferences(current => ({ ...current, ...saved.preferences, sampling: { ...defaultSampling, ...saved.preferences?.sampling }, selectedId: chats.some(chat => chat.id === saved.preferences?.selectedId) ? saved.preferences!.selectedId : chats[0].id }));
      setReady(true);
    }).catch(() => {
      if (!alive) return;
      const chat = newConversation();
      setConversations([chat]); setPreferences(current => ({ ...current, selectedId: chat.id }));
      setStorageError('瀏覽器無法保存資料。目前對話只會留在這個分頁，請匯出備份。'); setReady(true);
    });
    return () => { alive = false; };
  }, []);
  useEffect(() => {
    if (!ready) return;
    saver.current!.schedule({ conversations, preferences, removed: [...deletedIds.current] });
  }, [conversations, preferences, ready]);
  useEffect(() => {
    mounted.current = true;
    const flush = () => { void saver.current!.flush(); };
    const onVisibility = () => { if (document.hidden) flush(); };
    window.addEventListener('pagehide', flush);
    document.addEventListener('visibilitychange', onVisibility);
    return () => {
      mounted.current = false;
      window.removeEventListener('pagehide', flush);
      document.removeEventListener('visibilitychange', onVisibility);
      flush();
    };
  }, []);
  useEffect(() => { document.documentElement.dataset.theme = preferences.theme; }, [preferences.theme]);
  const update = useCallback((id: string, action: (chat: Conversation) => Conversation) => {
    setConversations(chats => chats.map(chat => chat.id === id ? { ...action(chat), updated: Date.now() } : chat));
  }, []);
  const add = () => {
    const chat = newConversation(); setConversations(chats => [chat, ...chats]); setPreferences(prefs => ({ ...prefs, selectedId: chat.id }));
  };
  const append = (id: string, messages: Message[]) => update(id, chat => ({ ...chat, title: chat.messages.length || chat.title !== '新對話' ? chat.title : messages[0].content.split('\n')[0].slice(0, 32) || '文字附件', messages: [...chat.messages, ...messages] }));
  const patchMessage = useCallback((conversationId: string, messageId: string, patch: Partial<Message> | ((message: Message) => Partial<Message>)) => update(conversationId, chat => ({ ...chat, messages: chat.messages.map(message => message.id === messageId ? { ...message, ...(typeof patch === 'function' ? patch(message) : patch) } : message) })), [update]);
  const replaceMessages = (id: string, messages: Message[]) => update(id, chat => ({ ...chat, title: chat.messages.length || chat.title !== '新對話' ? chat.title : messages[0]?.content.split('\n')[0].slice(0, 32) || chat.title, messages }));
  const rename = (id: string, title: string) => {
    const trimmed = title.trim();
    if (!trimmed || trimmed.length > 120) throw new Error('對話名稱須為 1 至 120 個字元');
    update(id, chat => ({ ...chat, title: trimmed }));
  };
  const remove = (id: string) => {
    const remaining = conversations.filter(chat => chat.id !== id);
    if (remaining.length === conversations.length) return;
    deletedIds.current.add(id);
    if (!remaining.length) remaining.push(newConversation());
    setConversations(remaining);
    setPreferences(current => ({ ...current, selectedId: current.selectedId === id ? remaining[0].id : current.selectedId }));
  };
  const removeTurn = (id: string, userId: string) => update(id, chat => ({ ...chat, messages: withoutTurn(chat, userId) }));
  const restore = (imported: Conversation[]) => {
    setConversations(current => [...imported, ...current]);
    setPreferences(current => ({ ...current, selectedId: imported[0].id }));
    return imported.length;
  };
  const importJson = (text: string) => restore(parseBackup(text));
  return { conversations, preferences, setPreferences, selected: conversations.find(chat => chat.id === preferences.selectedId), ready, storageError,
    add, append, patchMessage, replaceMessages, rename, remove, removeTurn, importJson, restore };
}
export function exportMarkdown(chat: Conversation) {
  const text = `# ${chat.title}\n\n` + chat.messages.map(message => `## ${message.role === 'user' ? '使用者' : 'LayerFerry'}\n\n${message.content}\n${message.phase === 'stopped' || message.phase === 'error' ? '\n> 回答未完成\n' : ''}`).join('\n');
  const url = URL.createObjectURL(new Blob([text], { type: 'text/markdown;charset=utf-8' }));
  const link = document.createElement('a'); link.href = url; link.download = `LayerFerry-${chat.id.slice(0, 8)}.md`; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function exportJson(chats: Conversation[]) {
  const backup = createBackup(chats);
  const url = URL.createObjectURL(backup.blob);
  const link = document.createElement('a'); link.href = url; link.download = `LayerFerry-backup-${new Date().toISOString().slice(0, 10)}.${backup.extension}`; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  return backup.extension;
}
