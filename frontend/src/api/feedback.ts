import { getApiBaseUrl } from "./chatStream";

export async function submitFeedback(
  queryLogId: string,
  rating: "up" | "down",
  comment?: string,
): Promise<void> {
  const payload: { query_log_id: string; rating: "up" | "down"; comment?: string } = {
    query_log_id: queryLogId,
    rating,
  };
  const trimmed = comment?.trim();
  if (trimmed) {
    payload.comment = trimmed;
  }

  const response = await fetch(`${getApiBaseUrl()}/feedback`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(payload),
  });

  if (!response.ok) {
    let detail = `Failed to submit feedback (${response.status})`;
    try {
      const errBody = (await response.json()) as { detail?: string };
      if (errBody.detail) {
        detail = errBody.detail;
      }
    } catch {
      // Keep default status message.
    }
    throw new Error(detail);
  }
}
