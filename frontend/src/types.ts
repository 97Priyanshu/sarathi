export interface SourceItem {
  index: number;
  chunk_id: string;
  title: string;
  page: number;
  passage: string;
  source_url: string | null;
  score: number;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: SourceItem[];
  abstained?: boolean;
  isStreaming?: boolean;
  error?: string;
}
