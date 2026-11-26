import type { HistoryTurn, SourceItem } from "../types";

export interface StreamHandlers {
  onSources: (sources: SourceItem[], abstained: boolean) => void;
  onToken: (token: string) => void;
  onDone: (abstained: boolean, queryLogId?: string) => void;
  onError: (detail: string) => void;
}

export function getApiBaseUrl(): string {
  const configured = import.meta.env.VITE_API_URL as string | undefined;
  const base = configured && configured.trim().length > 0 ? configured.trim() : "http://localhost:8000";
  return base.replace(/\/+$/, "");
}

function parseSseFrame(
  rawFrame: string,
  handlers: StreamHandlers,
): void {
  const lines = rawFrame.split(/\r?\n/);
  let eventName = "message";
  const dataLines: string[] = [];

  for (const line of lines) {
    if (line.startsWith("event:")) {
      eventName = line.slice("event:".length).trim();
    } else if (line.startsWith("data:")) {
      dataLines.push(line.slice("data:".length).trimStart());
    }
  }

  if (dataLines.length === 0) {
    return;
  }

  const payload = JSON.parse(dataLines.join("\n")) as Record<string, unknown>;

  if (eventName === "sources") {
    const sources = Array.isArray(payload.sources) ? (payload.sources as SourceItem[]) : [];
    const abstained = Boolean(payload.abstained);
    handlers.onSources(sources, abstained);
  } else if (eventName === "token") {
    const token = typeof payload.token === "string" ? payload.token : "";
    if (token.length > 0) {
      handlers.onToken(token);
    }
  } else if (eventName === "done") {
    const queryLogId =
      typeof payload.query_log_id === "string" ? payload.query_log_id : undefined;
    handlers.onDone(Boolean(payload.abstained), queryLogId);
  } else if (eventName === "error") {
    const detail = typeof payload.detail === "string" ? payload.detail : "Request failed.";
    handlers.onError(detail);
  }
}

export async function streamChat(
  question: string,
  handlers: StreamHandlers,
  signal?: AbortSignal,
  history?: HistoryTurn[],
): Promise<void> {
  const payload: { question: string; history?: HistoryTurn[] } = { question };
  if (history && history.length > 0) {
    payload.history = history;
  }

  const response = await fetch(`${getApiBaseUrl()}/chat/stream`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    },
    body: JSON.stringify(payload),
    signal,
  });

  if (!response.ok) {
    let detail = `Server returned ${response.status}`;
    try {
      const errBody = (await response.json()) as { detail?: string };
      if (errBody.detail) {
        detail = errBody.detail;
      }
    } catch {
      // Keep default status detail if response body is not JSON.
    }
    throw new Error(detail);
  }

  if (!response.body) {
    throw new Error("Streaming response body is unavailable.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) {
      break;
    }

    buffer += decoder.decode(value, { stream: true });
    const frames = buffer.split(/\r?\n\r?\n/);
    buffer = frames.pop() ?? "";

    for (const frame of frames) {
      if (frame.trim().length > 0) {
        parseSseFrame(frame, handlers);
      }
    }
  }

  buffer += decoder.decode();
  if (buffer.trim().length > 0) {
    parseSseFrame(buffer, handlers);
  }
}
