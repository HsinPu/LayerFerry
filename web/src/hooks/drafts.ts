import { useCallback, useEffect, useRef, useState } from 'react';
import type { Conversation } from '../types';

export interface ChatDraft {
  text: string;
  attachment: { name: string; text: string } | null;
  error: string | null;
  reading: boolean;
}
export type DraftUpdate = (draft: ChatDraft) => ChatDraft;
const emptyDraft: ChatDraft = { text: '', attachment: null, error: null, reading: false };

export function composeDraft(draft: ChatDraft): string {
  return [draft.text.trim(), draft.attachment ? `文字附件：${draft.attachment.name}\n\n${draft.attachment.text}` : ''].filter(Boolean).join('\n\n');
}

/** App-owned session drafts survive page and conversation navigation. */
export function useConversationDrafts(conversations: Conversation[]) {
  const [drafts, setDrafts] = useState<Map<string, ChatDraft>>(() => new Map());
  const liveIds = useRef(new Set<string>());
  liveIds.current = new Set(conversations.map(conversation => conversation.id));
  const update = useCallback((id: string, action: DraftUpdate) => {
    setDrafts(current => {
      // Attachment reads and preflight errors can arrive after deleting a chat.
      if (!liveIds.current.has(id)) return current;
      const next = new Map(current);
      next.set(id, action(current.get(id) ?? emptyDraft));
      return next;
    });
  }, []);
  useEffect(() => {
    setDrafts(current => {
      if ([...current.keys()].every(id => liveIds.current.has(id))) return current;
      return new Map([...current].filter(([id]) => liveIds.current.has(id)));
    });
  }, [conversations]);
  return { get: (id?: string) => id ? drafts.get(id) ?? emptyDraft : emptyDraft, update };
}
