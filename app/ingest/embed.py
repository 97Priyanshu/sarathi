"""Gemini embedding client with batching, retry/backoff, L2 normalization, and DB caching."""

from __future__ import annotations

import asyncio
import hashlib
import math
from dataclasses import dataclass

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from app.core.config import get_settings
from app.db.models import EmbeddingCache

DEFAULT_BATCH_SIZE = 25
DEFAULT_TASK_TYPE = "RETRIEVAL_DOCUMENT"
BATCH_DELAY_SECONDS = 16.0


def compute_text_hash(text: str) -> str:
    """Return the SHA-256 hex digest of UTF-8 encoded text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def l2_normalize(vector: list[float]) -> list[float]:
    """Return the L2-normalized copy of a float vector."""
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0.0:
        return list(vector)
    return [x / norm for x in vector]


def _is_retryable_error(exc: BaseException) -> bool:
    """Return True for HTTP 429, 5xx API errors, or transient transport errors."""
    if isinstance(exc, genai_errors.APIError):
        code = exc.code or 0
        return code == 429 or (500 <= code < 600)
    return isinstance(exc, (httpx.TimeoutException, httpx.NetworkError))


@dataclass(frozen=True)
class EmbedResult:
    """Result of embedding a list of texts with cache accounting."""

    vectors: list[list[float]]
    new_count: int
    reused_count: int


class GeminiEmbedder:
    """Batching Gemini embedder with exponential backoff and Postgres cache."""

    def __init__(
        self,
        client: genai.Client | None = None,
        model: str | None = None,
        dim: int | None = None,
        task_type: str = DEFAULT_TASK_TYPE,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        settings = get_settings()
        self.model = model or settings.EMBEDDING_MODEL
        self.dim = dim or settings.EMBEDDING_DIM
        self.task_type = task_type
        self.batch_size = batch_size
        self._client = client or genai.Client(api_key=settings.GEMINI_API_KEY)

    @retry(
        retry=retry_if_exception(_is_retryable_error),
        wait=wait_exponential(multiplier=5, min=15, max=65),
        stop=stop_after_attempt(6),
        reraise=True,
    )
    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a single batch of texts via Gemini and L2-normalize each vector."""
        if not texts:
            return []

        response = self._client.models.embed_content(
            model=self.model,
            contents=texts,
            config=types.EmbedContentConfig(
                task_type=self.task_type,
                output_dimensionality=self.dim,
            ),
        )
        embeddings = response.embeddings or []
        if len(embeddings) != len(texts):
            raise RuntimeError(
                f"Expected {len(texts)} embeddings from Gemini, got {len(embeddings)}"
            )
        return [l2_normalize(list(item.values or [])) for item in embeddings]

    async def embed_texts(
        self,
        session: AsyncSession,
        texts: list[str],
    ) -> EmbedResult:
        """Embed texts using embedding_cache (text_hash + model + dim) for deduplication."""
        if not texts:
            return EmbedResult(vectors=[], new_count=0, reused_count=0)

        hashes = [compute_text_hash(t) for t in texts]
        unique_hashes = list(dict.fromkeys(hashes))

        stmt = select(EmbeddingCache.text_hash, EmbeddingCache.embedding).where(
            EmbeddingCache.text_hash.in_(unique_hashes),
            EmbeddingCache.model == self.model,
            EmbeddingCache.dim == self.dim,
        )
        rows = (await session.execute(stmt)).all()
        cached: dict[str, list[float]] = {
            row.text_hash: [float(x) for x in row.embedding] for row in rows
        }

        missing_pairs: list[tuple[str, str]] = []
        seen_missing: set[str] = set()
        for text, text_hash in zip(texts, hashes, strict=True):
            if text_hash not in cached and text_hash not in seen_missing:
                seen_missing.add(text_hash)
                missing_pairs.append((text_hash, text))

        new_rows: list[dict[str, object]] = []
        for start in range(0, len(missing_pairs), self.batch_size):
            batch = missing_pairs[start : start + self.batch_size]
            batch_texts = [text for _, text in batch]
            vectors = await asyncio.to_thread(self.embed_batch, batch_texts)
            for (text_hash, _), vec in zip(batch, vectors, strict=True):
                cached[text_hash] = vec
                new_rows.append(
                    {
                        "text_hash": text_hash,
                        "model": self.model,
                        "dim": self.dim,
                        "embedding": vec,
                    }
                )
            if start + self.batch_size < len(missing_pairs):
                await asyncio.sleep(BATCH_DELAY_SECONDS)

        if new_rows:
            insert_stmt = (
                pg_insert(EmbeddingCache)
                .values(new_rows)
                .on_conflict_do_nothing(index_elements=["text_hash", "model", "dim"])
            )
            await session.execute(insert_stmt)

        result_vectors = [cached[h] for h in hashes]
        new_count = len(new_rows)
        reused_count = len(texts) - new_count
        return EmbedResult(
            vectors=result_vectors,
            new_count=new_count,
            reused_count=reused_count,
        )