"""Vector similarity retrieval over ingested document chunks."""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.models import Chunk, Document
from app.ingest.embed import GeminiEmbedder

QUERY_TASK_TYPE = "RETRIEVAL_QUERY"


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved document chunk with citation metadata and similarity score."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    text: str
    title: str
    page: int
    source_url: str | None
    score: float


async def embed_query(
    question: str,
    embedder: GeminiEmbedder | None = None,
) -> list[float]:
    """Embed a user question using the query task type, configured dim, and L2 normalization."""
    client = embedder or GeminiEmbedder(task_type=QUERY_TASK_TYPE)
    vectors = await asyncio.to_thread(client.embed_batch, [question])
    return vectors[0]


async def search_chunks(
    session: AsyncSession,
    query_vector: list[float],
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    """Return top_k chunks ordered by cosine similarity with document metadata."""
    k = top_k if top_k is not None else get_settings().TOP_K
    if k <= 0:
        return []

    distance = Chunk.embedding.cosine_distance(query_vector)
    similarity = (1.0 - distance).label("score")

    stmt = (
        select(
            Chunk.id.label("chunk_id"),
            Chunk.document_id,
            Chunk.text,
            Chunk.page_number.label("page"),
            Document.title,
            Document.source_url,
            similarity,
        )
        .join(Document, Chunk.document_id == Document.id)
        .where(Chunk.embedding.is_not(None))
        .order_by(distance.asc())
        .limit(k)
    )
    rows = (await session.execute(stmt)).all()
    return [
        RetrievedChunk(
            chunk_id=row.chunk_id,
            document_id=row.document_id,
            text=row.text,
            title=row.title,
            page=row.page,
            source_url=row.source_url,
            score=float(row.score),
        )
        for row in rows
    ]


async def retrieve_chunks(
    session: AsyncSession,
    question: str,
    top_k: int | None = None,
    embedder: GeminiEmbedder | None = None,
) -> list[RetrievedChunk]:
    """Embed the question and return top_k matching chunks by cosine similarity."""
    cleaned = question.strip()
    if not cleaned:
        return []
    query_vector = await embed_query(cleaned, embedder=embedder)
    return await search_chunks(session, query_vector, top_k=top_k)


def should_abstain(
    chunks: list[RetrievedChunk],
    min_score: float | None = None,
) -> bool:
    """Return True when no chunks were retrieved or the best score is below MIN_SCORE."""
    if not chunks:
        return True
    threshold = min_score if min_score is not None else get_settings().MIN_SCORE
    best_score = max(chunk.score for chunk in chunks)
    return best_score < threshold
