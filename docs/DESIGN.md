# Sarathi Design & Observability

## Overview

Sarathi is a retrieval-augmented generation (RAG) assistant for MP and central government schemes (Hindi, English, and Hinglish) with inline `[n]` citations.

## What Is Stored (Observability & Feedback)

### `query_logs` table

Every `/chat` and `/chat/stream` request writes a row to `query_logs` containing:

- `id` (`UUID`): Unique query log identifier, returned as `query_log_id` in `POST /chat` responses and in the `done` SSE event of `POST /chat/stream`.
- `question` (`Text`): The user's submitted question.
- `answer` (`Text | null`): The generated answer text or abstention message.
- `retrieved_chunk_ids` (`JSONB`): Ordered list of retrieved `chunks.id` strings.
- `retrieved_scores` (`JSONB`): Mapping of `chunk_id -> score` (rounded to 6 decimal places) for the retrieved/reranked chunks.
- `top_score` (`Float | null`): Highest score among retrieved chunks.
- `abstained` (`Boolean`): Whether the system abstained due to low retrieval/rerank score or missing chunks.
- `latency_ms` (`JSONB`): Per-stage timings in milliseconds:
  - `rewrite_ms`: Query rewriting stage latency.
  - `retrieval_ms`: Vector/keyword/hybrid retrieval stage latency.
  - `rerank_ms`: Reranking stage latency.
  - `llm_first_token_ms`: Time from LLM call start to first streamed token (`null` when abstained).
  - `total_ms`: End-to-end request latency.
- `models` (`JSONB`): Model names used per active stage (`embedding`, `rewrite`, `rerank`, `llm`).
- `token_counts` (`JSONB`): Aggregated `input_tokens`, `output_tokens`, `total_tokens` across LLM stages, plus per-stage breakdowns (`llm`, `rewrite`, `rerank`) when available.
- `estimated_cost_usd` (`Float | null`): Estimated request cost in USD computed from `token_counts` using `LLM_INPUT_PRICE_PER_1M_USD` and `LLM_OUTPUT_PRICE_PER_1M_USD` in configuration.
- `created_at` (`DateTime(timezone=True)`): UTC timestamp of the log entry.

### `feedback` table

User ratings submitted via `POST /feedback` are stored in `feedback`:

- `id` (`UUID`): Unique feedback identifier.
- `query_log_id` (`UUID`, FK -> `query_logs.id` `ON DELETE CASCADE`): Associated query log entry.
- `rating` (`String(16)`): `"up"` or `"down"`.
- `comment` (`Text | null`): Optional user comment (primarily provided on thumbs-down).
- `created_at` (`DateTime(timezone=True)`): UTC timestamp of feedback submission.

## Security & Privacy

- API keys (`GEMINI_API_KEY`, `COHERE_API_KEY`) and `ADMIN_TOKEN` are never logged or persisted in `query_logs` or `feedback`.
- `GET /admin/stats` and `GET /admin/weak-answers` require a matching `ADMIN_TOKEN` request header (verified with constant-time comparison). If `ADMIN_TOKEN` is unset, all admin requests are rejected with `401 Unauthorized`.
