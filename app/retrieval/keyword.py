"""PostgreSQL full-text keyword search over pre-tokenized document chunks.

Uses ``to_tsquery('simple', ...)`` with OR-joined tokens produced by
``app.retrieval.tokenize.tokenize`` and ranks matches via ``ts_rank_cd``.

Limitation:
    Keyword search matches exact script tokens in ``chunks.fts``. A Hinglish
    (Latin-script) query cannot keyword-match Devanagari text in Hindi PDFs;
    use ``vector`` or ``hybrid`` mode for cross-script retrieval.
"""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.models import Chunk, Document
from app.retrieval.tokenize import tokenize
from app.retrieval.vector import RetrievedChunk


def build_or_tsquery_text(question: str) -> str:
    """Tokenize a question and join tokens with ``|`` for an OR tsquery."""
    tokens = tokenize(question)
    return " | ".join(tokens)


async def search_keyword(
    session: AsyncSession,
    question: str,
    top_k: int | None = None,
    chunk_set: str | None = None,
) -> list[RetrievedChunk]:
    """Return top_k chunks matching the tokenized question via ts_rank_cd."""
    k = top_k if top_k is not None else get_settings().TOP_K
    if k <= 0:
        return []

    query_text = build_or_tsquery_text(question)
    if not query_text:
        return []

    tsquery = func.to_tsquery("simple", query_text)
    rank = func.ts_rank_cd(Chunk.fts, tsquery).label("score")

    stmt = (
        select(
            Chunk.id.label("chunk_id"),
            Chunk.document_id,
            Chunk.text,
            Chunk.page_number.label("page"),
            Document.title,
            Document.file_name,
            Document.source_url,
            rank,
        )
        .join(Document, Chunk.document_id == Document.id)
        .where(Chunk.fts.bool_op("@@")(tsquery))
    )
    if chunk_set is not None:
        stmt = stmt.where(Chunk.chunk_set == chunk_set)
    stmt = stmt.order_by(rank.desc()).limit(k)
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
            file_name=row.file_name,
        )
        for row in rows
    ]
