"""Post-retrieval reranker interface and backends (none, cohere, llm)."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import replace
from typing import Any, Literal, Protocol

import httpx
from google import genai
from google.genai import types

from app.core.config import get_settings
from app.llm.gemini import TokenUsage, extract_token_usage
from app.retrieval.vector import RetrievedChunk

logger = logging.getLogger(__name__)

RerankerMode = Literal["none", "cohere", "llm"]

COHERE_RERANK_URL = "https://api.cohere.com/v2/rerank"
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


class Reranker(Protocol):
    """Interface for post-retrieval passage rerankers."""

    async def rerank(
        self,
        question: str,
        chunks: Sequence[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Rerank candidate chunks for relevance to question and return top_k."""
        ...


class NoopReranker:
    """Pass-through reranker that preserves retrieval order and scores."""

    async def rerank(
        self,
        question: str,
        chunks: Sequence[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Return up to top_k chunks unchanged."""
        if top_k <= 0 or not chunks:
            return []
        return list(chunks[:top_k])


class CohereReranker:
    """Multilingual reranker backed by Cohere Rerank API v2 via httpx."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        client: httpx.AsyncClient | None = None,
        timeout: float = 15.0,
    ) -> None:
        settings = get_settings()
        self.api_key = api_key if api_key is not None else settings.COHERE_API_KEY
        self.model = model or settings.COHERE_RERANK_MODEL
        self._client = client
        self.timeout = timeout

    async def rerank(
        self,
        question: str,
        chunks: Sequence[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Rerank chunks using Cohere /v2/rerank and return top_k with relevance scores."""
        if top_k <= 0 or not chunks:
            return []
        if not self.api_key:
            raise ValueError("COHERE_API_KEY is required when RERANKER=cohere")

        payload = {
            "model": self.model,
            "query": question,
            "documents": [chunk.text for chunk in chunks],
            "top_n": min(top_k, len(chunks)),
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        if self._client is not None:
            response = await self._client.post(
                COHERE_RERANK_URL,
                json=payload,
                headers=headers,
            )
        else:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(
                    COHERE_RERANK_URL,
                    json=payload,
                    headers=headers,
                )

        response.raise_for_status()
        data = response.json()
        results = data.get("results", [])

        reranked: list[RetrievedChunk] = []
        seen: set[int] = set()
        for item in results:
            idx = int(item["index"])
            if 0 <= idx < len(chunks) and idx not in seen:
                seen.add(idx)
                score = float(item["relevance_score"])
                reranked.append(replace(chunks[idx], score=score))
        return reranked[:top_k]


def _build_llm_rerank_prompt(question: str, chunks: Sequence[RetrievedChunk]) -> str:
    passages = "\n\n".join(
        f"[{idx}] {chunk.title} (p.{chunk.page}):\n{chunk.text}"
        for idx, chunk in enumerate(chunks)
    )
    return (
        "Score each candidate passage from 0 to 10 for how relevant it is to answering "
        "the question (0 = completely irrelevant, 10 = directly answers the question).\n"
        "Return ONLY valid JSON with this exact schema:\n"
        '{"scores": [{"index": 0, "score": 8}]}\n\n'
        f"Question: {question}\n\n"
        f"Passages:\n{passages}"
    )


def _parse_llm_scores(raw_text: str, num_chunks: int) -> dict[int, float]:
    """Parse 0-10 scores from Gemini JSON output and normalize them to [0.0, 1.0]."""
    cleaned = _FENCE_RE.sub("", raw_text.strip()).strip()
    parsed: Any = json.loads(cleaned)

    if isinstance(parsed, dict):
        items = parsed.get("scores")
    elif isinstance(parsed, list):
        items = parsed
    else:
        raise ValueError("Unexpected JSON root type for LLM rerank response")

    if not isinstance(items, list):
        raise ValueError("Expected 'scores' to be a JSON list")

    scores: dict[int, float] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        idx_raw = item.get("index")
        score_raw = item.get("score")
        if isinstance(idx_raw, bool) or not isinstance(idx_raw, int):
            continue
        if isinstance(score_raw, bool) or not isinstance(score_raw, (int, float)):
            continue
        if 0 <= idx_raw < num_chunks and idx_raw not in scores:
            clamped = max(0.0, min(10.0, float(score_raw)))
            scores[idx_raw] = clamped / 10.0

    if not scores:
        raise ValueError("No valid passage scores found in LLM rerank response")
    return scores


class GeminiLLMReranker:
    """Listwise Gemini reranker scoring passages 0-10 in one JSON call."""

    def __init__(
        self,
        client: genai.Client | None = None,
        model: str | None = None,
        temperature: float = 0.0,
    ) -> None:
        settings = get_settings()
        self.model = model or settings.LLM_MODEL
        self.temperature = temperature
        self._client = client or genai.Client(api_key=settings.GEMINI_API_KEY)
        self.last_usage: TokenUsage = TokenUsage()

    async def rerank(
        self,
        question: str,
        chunks: Sequence[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Score all chunks in one Gemini call; fall back to original order on failure."""
        self.last_usage = TokenUsage()
        if top_k <= 0 or not chunks:
            return []

        prompt = _build_llm_rerank_prompt(question, chunks)
        config = types.GenerateContentConfig(
            temperature=self.temperature,
            response_mime_type="application/json",
        )

        try:
            response = await self._client.aio.models.generate_content(
                model=self.model,
                contents=prompt,
                config=config,
            )
            self.last_usage = extract_token_usage(response)
            raw_text = getattr(response, "text", None) or ""
            scores = _parse_llm_scores(raw_text, len(chunks))
        except Exception as exc:
            logger.warning("LLM reranker failed (%s); falling back to original order", exc)
            return list(chunks[:top_k])

        scored_indices = sorted(
            scores.keys(),
            key=lambda idx: (-scores[idx], idx),
        )
        reranked = [replace(chunks[idx], score=scores[idx]) for idx in scored_indices]
        if len(reranked) < top_k:
            for idx, chunk in enumerate(chunks):
                if idx not in scores:
                    reranked.append(replace(chunk, score=0.0))
                    if len(reranked) >= top_k:
                        break
        return reranked[:top_k]


def get_reranker(mode: RerankerMode | None = None) -> Reranker:
    """Instantiate the configured or specified reranker backend."""
    active_mode: str = mode if mode is not None else get_settings().RERANKER
    if active_mode == "none":
        return NoopReranker()
    if active_mode == "cohere":
        return CohereReranker()
    if active_mode == "llm":
        return GeminiLLMReranker()
    raise ValueError(f"Unsupported RERANKER: {active_mode!r}")
