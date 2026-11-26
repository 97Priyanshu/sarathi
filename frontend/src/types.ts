export interface SourceItem {
  index: number;
  chunk_id: string;
  title: string;
  page: number;
  passage: string;
  source_url: string | null;
  score: number;
}

export interface HistoryTurn {
  role: "user" | "assistant";
  content: string;
}

export interface MessageFeedback {
  rating: "up" | "down";
  comment?: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: SourceItem[];
  abstained?: boolean;
  queryLogId?: string;
  feedback?: MessageFeedback;
  isStreaming?: boolean;
  error?: string;
}
