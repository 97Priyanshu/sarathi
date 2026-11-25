"""Tests for SQLAlchemy database models and pgvector persistence."""

from __future__ import annotations

import uuid

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.core.config import get_settings
from app.db.models import EMBEDDING_DIM, Chunk, Document


async def test_insert_and_read_chunk_with_embedding() -> None:
    """Insert a Document and Chunk with an embedding vector and read it back."""
    settings = get_settings()
    engine = create_async_engine(settings.DATABASE_URL, poolclass=NullPool)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    doc_id = uuid.uuid4()
    chunk_id = uuid.uuid4()
    unique_hash = f"test-hash-{uuid.uuid4().hex}"
    embedding = [float(i % 7) * 0.1 for i in range(EMBEDDING_DIM)]

    try:
        async with session_factory() as session:
            doc = Document(
                id=doc_id,
                title="Test Scheme Guidelines",
                scheme="test_scheme",
                language="en",
                file_name="test.pdf",
                file_hash=unique_hash,
                page_count=1,
                status="indexed",
            )
            chunk = Chunk(
                id=chunk_id,
                document_id=doc_id,
                page_number=1,
                chunk_index=0,
                text="Sample eligibility criteria for test scheme.",
                text_hash=f"chunk-hash-{uuid.uuid4().hex}",
                language="en",
                char_count=44,
                embedding=embedding,
            )
            session.add_all([doc, chunk])
            await session.commit()

        async with session_factory() as session:
            result = await session.execute(select(Chunk).where(Chunk.id == chunk_id))
            fetched = result.scalar_one()

            assert fetched.id == chunk_id
            assert fetched.document_id == doc_id
            assert fetched.page_number == 1
            assert fetched.chunk_index == 0
            assert fetched.text == "Sample eligibility criteria for test scheme."
            assert fetched.embedding is not None
            assert len(fetched.embedding) == EMBEDDING_DIM
            assert list(fetched.embedding) == pytest.approx(embedding, rel=1e-5)

            # Clean up test document (cascades to chunk)
            doc_row = await session.get(Document, doc_id)
            if doc_row is not None:
                await session.delete(doc_row)
                await session.commit()
    finally:
        await engine.dispose()
