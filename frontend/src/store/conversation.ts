import { create } from "zustand";

import type { ChatReply } from "../api/types";

export type Message = { role: "user"; text: string } | { role: "assistant"; text: string; reply: ChatReply };

/** The chat survives moving between pages, but is not saved anywhere. */
export const useConversation = create<{ messages: Message[] }>()(() => ({ messages: [] }));
