import { useState } from 'react';
import { ChatPage } from './pages/ChatPage';
import { MonitorPage } from './pages/MonitorPage';
import { AboutPage } from './pages/AboutPage';
import { useConversations } from './hooks/storage';
import { useMonitor } from './hooks/monitor';
import { useChat } from './hooks/chat';
import { useConversationDrafts } from './hooks/drafts';
import { EngineBadge, Icon } from './components/common';
type Page = 'chat' | 'monitor' | 'about';
const tabs: { id: Page; label: string }[] = [{ id: 'chat', label: '聊天' }, { id: 'monitor', label: '監控' }, { id: 'about', label: '關於' }];
export default function App() {
  const [page, setPage] = useState<Page>('chat');
  const storage = useConversations();
  const drafts = useConversationDrafts(storage.conversations);
  const monitor = useMonitor();
  const chat = useChat(storage, monitor);
  return <><a href="#main-content" className="skip-link">跳到主要內容</a><header className="topbar"><a className="brand" href="#" onClick={event => { event.preventDefault(); setPage('chat'); }} aria-label="LayerFerry 首頁"><span className="brand-mark" aria-hidden="true"><i /><i /><i /></span><span>LayerFerry<small>本機推論工作台</small></span></a><nav className="main-navigation" aria-label="主要導覽">{tabs.map(tab => <button key={tab.id} onClick={() => setPage(tab.id)} aria-current={page === tab.id ? 'page' : undefined} className={page === tab.id ? 'active' : ''}><Icon name={tab.id} size={18} />{tab.label}</button>)}</nav><div className="topbar-right"><EngineBadge state={monitor.status?.state} ready={monitor.status?.ready} /><button className="icon-button theme-button" onClick={() => storage.setPreferences(preferences => ({ ...preferences, theme: preferences.theme === 'dark' ? 'light' : 'dark' }))} aria-label={`切換為${storage.preferences.theme === 'dark' ? '淺色' : '深色'}主題`}><Icon name={storage.preferences.theme === 'dark' ? 'sun' : 'moon'} /></button></div></header>{monitor.error && <div className="connection-notice" role="status">{monitor.error}{monitor.lastUpdated && ` · 最後成功更新 ${new Date(monitor.lastUpdated).toLocaleTimeString('zh-TW')}`}</div>}<main id="main-content" tabIndex={-1} className={`main-content ${page === 'chat' ? 'chat-content' : ''}`}>{page === 'chat' ? <ChatPage storage={storage} chat={chat} monitor={monitor} drafts={drafts} /> : page === 'monitor' ? <MonitorPage monitor={monitor} /> : <AboutPage monitor={monitor} />}</main></>;
}
