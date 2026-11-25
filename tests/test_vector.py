"""Tests for vector similarity retrieval."""

from __future__ import annotations

import math
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.core.config import get_settings
from app.db.models import EMBEDDING_DIM, Chunk, Document
from app.ingest.embed import GeminiEmbedder, compute_text_hash
from app.retrieval.vector import (
    QUERY_TASK_TYPE,
    RetrievedChunk,
    embed_query,
    retrieve_chunks,
    should_abstain,
)


async def test_embed_query_uses_query_task_type_and_normalizes() -> None:
    """embed_query uses RETRIEVAL_QUERY task type, configured dim, and L2-normalizes."""
    mock_client = MagicMock()
    raw_vec = [3.0, 4.0] + [0.0] * (EMBEDDING_DIM - 2)
    mock_client.models.embed_content.return_value = SimpleNamespace(
        embeddings=[SimpleNamespace(values=raw_vec)]
    )

    embedder = GeminiEmbedder(
        client=mock_client,
        model="gemini-embedding-001",
        dim=EMBEDDING_DIM,
        task_type=QUERY_TASK_TYPE,
    )
    vec = await embed_query("What is Ladli Behna Yojana?", embedder=embedder)

    _, kwargs = mock_client.models.embed_content.call_args
    assert kwargs["config"].task_type == "RETRIEVAL_QUERY"
    assert kwargs["config"].output_dimensionality == EMBEDDING_DIM
    assert len(vec) == EMBEDDING_DIM
    assert math.isclose(sum(x * x for x in vec), 1.0, rel_tol=1e-6)
    assert vec[:2] == pytest.approx([0.6, 0.8])


async def test_retrieve_chunks_orders_by_cosine_similarity() -> None:
    """retrieve_chunks returns top_k chunks with metadata ordered by cosine similarity."""
    settings = get_settings()
    engine = create_async_engine(settings.DATABASE_URL, poolclass=NullPool)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    doc_id = uuid.uuid4()
    vec_match = [1.0] + [0.0] * (EMBEDDING_DIM - 1)
    vec_other = [0.0, 1.0] + [0.0] * (EMBEDDING_DIM - 2)

    mock_embedder = MagicMock(spec=GeminiEmbedder)
    mock_embedder.embed_batch.return_value = [vec_match]

    try:
        async with session_factory() as session:
            doc = Document(
                id=doc_id,
                title="Ladli Behna Guidelines",
                scheme="ladli_behna",
                language="en",
                source_url="https://example.gov.in/ladli-behna.pdf",
                file_name=f"test_{doc_id.hex}.pdf",
                file_hash=uuid.uuid4().hex + uuid.uuid4().hex,
                status="ingested",
            )
            c1 = Chunk(
                document_id=doc_id,
                page_number=2,
                chunk_index=0,
                text="Eligible women receive Rs 1250 per month.",
                text_hash=compute_text_hash("Eligible women receive Rs 1250 per month."),
                char_count=41,
                embedding=vec_match,
            )
            c2 = Chunk(
                document_id=doc_id,
                page_number=5,
                chunk_index=1,
                text="Unrelated administrative appendix.",
                text_hash=compute_text_hash("Unrelated administrative appendix."),
                char_count=34,
                embedding=vec_other,
            )
            session.add_all([doc, c1, c2])
            await session.commit()

        async with session_factory() as session:
            results = await retrieve_chunks(
                session,
                "How much money in Ladli Behna?",
                top_k=2,
                embedder=mock_embedder,
            )

        assert len(results) >= 1
        top = results[0]
        assert top.title == "Ladli Behna Guidelines"
        assert top.page == 2
        assert top.source_url == "https://example.gov.in/ladli-behna.pdf"
        assert top.score == pytest.approx(1.0, abs=1e-4)
        if len(results) > 1:
            assert results[0].score >= results[1].score
    finally:
        async with session_factory() as session:
            await session.execute(delete(Document).where(Document.id == doc_id))
            await session.commit()
        await engine.dispose()


def test_should_abstain() -> None:
    """should_abstain returns True when empty or best score < min_score."""
    assert should_abstain([], min_score=0.35) is True

    low = RetrievedChunk(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        text="text",
        title="Doc",
        page=1,
        source_url=None,
        score=0.2,
    )
    high = RetrievedChunk(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        text="text",
        title="Doc",
        page=1,
        source_url=None,
        score=0.7,
    )
    assert should_abstain([low], min_score=0.35) is True
    assert should_abstain([low, high], min_score=0.35) is False
