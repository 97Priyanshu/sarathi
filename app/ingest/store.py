"""Database persistence for ingested documents and chunks."""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Chunk, ChunkSet, Document
from app.ingest.chunk import PageChunk
from app.ingest.embed import compute_text_hash
from app.retrieval.tokenize import tokenize_for_fts


@dataclass(frozen=True)
class DocumentMetadata:
    """Metadata for a source PDF to be upserted into the documents table."""

    title: str
    file_name: str
    file_hash: str
    page_count: int
    scheme: str | None = None
    language: str | None = None
    source_url: str | None = None
    source_date: date | None = None


def compute_file_hash(file_path: str | Path) -> str:
    """Return the SHA-256 hex digest of a file's contents."""
    hasher = hashlib.sha256()
    with Path(file_path).open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


async def upsert_chunk_set(
    session: AsyncSession,
    name: str,
    chunk_size: int,
    overlap: int,
) -> None:
    """Create or update a named chunk_sets record."""
    stmt = (
        pg_insert(ChunkSet)
        .values(name=name, chunk_size=chunk_size, overlap=overlap)
        .on_conflict_do_update(
            index_elements=["name"],
            set_={"chunk_size": chunk_size, "overlap": overlap},
        )
    )
    await session.execute(stmt)
    await session.flush()


async def upsert_document(
    session: AsyncSession,
    meta: DocumentMetadata,
    force: bool = False,
    chunk_set: str = "default",
) -> tuple[Document, bool]:
    """Upsert a Document by file_hash for a given chunk_set.

    Returns (document, skipped). When skipped is True, chunks for this
    (document, chunk_set) already existed and force was False.
    """
    stmt = select(Document).where(Document.file_hash == meta.file_hash)
    existing = (await session.execute(stmt)).scalar_one_or_none()

    if existing is not None:
        has_set_chunks = (
            await session.execute(
                select(Chunk.id)
                .where(Chunk.document_id == existing.id, Chunk.chunk_set == chunk_set)
                .limit(1)
            )
        ).scalar_one_or_none()
        if has_set_chunks is not None and not force:
            return existing, True
        existing.title = meta.title
        existing.scheme = meta.scheme
        existing.language = meta.language
        existing.source_url = meta.source_url
        existing.source_date = meta.source_date
        existing.file_name = meta.file_name
        existing.page_count = meta.page_count
        existing.status = "processing"
        await session.execute(
            delete(Chunk).where(Chunk.document_id == existing.id, Chunk.chunk_set == chunk_set)
        )
        await session.flush()
        return existing, False

    doc = Document(
        title=meta.title,
        scheme=meta.scheme,
        language=meta.language,
        source_url=meta.source_url,
        source_date=meta.source_date,
        file_name=meta.file_name,
        file_hash=meta.file_hash,
        page_count=meta.page_count,
        status="processing",
    )
    session.add(doc)
    await session.flush()
    return doc, False


async def save_chunks(
    session: AsyncSession,
    document: Document,
    chunks: list[PageChunk],
    embeddings: list[list[float]],
    chunk_set: str = "default",
) -> int:
    """Insert chunks with their embeddings and mark the document as indexed."""
    if len(chunks) != len(embeddings):
        raise ValueError(
            f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})"
        )

    rows = [
        Chunk(
            id=uuid.uuid4(),
            document_id=document.id,
            chunk_set=chunk_set,
            page_number=chunk.page,
            chunk_index=chunk.index,
            text=chunk.text,
            fts_text=tokenize_for_fts(chunk.text),
            text_hash=compute_text_hash(chunk.text),
            language=chunk.language,
            char_count=len(chunk.text),
            embedding=embedding,
        )
        for chunk, embedding in zip(chunks, embeddings, strict=True)
    ]
    if rows:
        session.add_all(rows)

    document.status = "indexed"
    await session.commit()
    return len(rows)
