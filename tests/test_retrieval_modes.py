"""Fixture DB tests for keyword, vector, and hybrid retrieval modes."""

from __future__ import annotations

import uuid
from unittest.mock import MagicMock

import pytest
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.core.config import get_settings
from app.db.models import EMBEDDING_DIM, Document
from app.ingest.chunk import PageChunk
from app.ingest.embed import GeminiEmbedder
from app.ingest.store import save_chunks
from app.retrieval.keyword import search_keyword
from app.retrieval.search import retrieve_chunks


async def test_keyword_and_hybrid_retrieval_with_fixture_db() -> None:
    """Verify keyword, vector, and hybrid modes on a small fixture DB.

    Also verifies that:
    - save_chunks populates fts_text and Postgres generates fts
    - Hindi Devanagari queries match Devanagari chunks
    - Hinglish (Latin-script) queries cannot keyword-match Devanagari text
    """
    settings = get_settings()
    engine = create_async_engine(settings.DATABASE_URL, poolclass=NullPool)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    doc_id = uuid.uuid4()
    marker_hi = f"hifix{doc_id.hex[:8]}"
    marker_en = f"enfix{doc_id.hex[:8]}"
    vec_hi = [1.0] + [0.0] * (EMBEDDING_DIM - 1)
    vec_en = [0.0, 1.0] + [0.0] * (EMBEDDING_DIM - 2)
    vec_other = [0.0, 0.0, 1.0] + [0.0] * (EMBEDDING_DIM - 3)

    mock_embedder = MagicMock(spec=GeminiEmbedder)
    mock_embedder.embed_batch.return_value = [vec_hi]

    hi_text = (
        f"लाड़ली बहना योजना {marker_hi} के तहत पात्र महिलाओं को प्रतिमाह 1250 रुपये दिए जाते हैं।"
    )
    en_text = (
        f"PM Kisan Samman Nidhi {marker_en} provides Rs 6000 per year to eligible farmers."
    )
    other_text = "General administrative appendix for state portal."

    try:
        async with session_factory() as session:
            doc = Document(
                id=doc_id,
                title="Schemes Fixture",
                scheme="fixture",
                language="hi",
                file_name=f"fixture_{doc_id.hex}.pdf",
                file_hash=uuid.uuid4().hex + uuid.uuid4().hex,
                page_count=3,
                status="processing",
            )
            session.add(doc)
            await session.flush()

            pages = [
                PageChunk(page=1, index=0, text=hi_text, language="hi"),
                PageChunk(page=2, index=0, text=en_text, language="en"),
                PageChunk(page=3, index=0, text=other_text, language="en"),
            ]
            inserted = await save_chunks(
                session,
                doc,
                pages,
                [vec_hi, vec_en, vec_other],
            )
            assert inserted == 3

        async with session_factory() as session:
            # 1. Hindi keyword query matches Devanagari chunk
            kw_hi = await search_keyword(session, f"लाड़ली बहना योजना {marker_hi}", top_k=5)
            assert len(kw_hi) >= 1
            assert kw_hi[0].document_id == doc_id
            assert kw_hi[0].page == 1
            assert kw_hi[0].score > 0

            # 2. English keyword query matches English chunk
            kw_en = await retrieve_chunks(
                session, marker_en, top_k=5, mode="keyword"
            )
            assert len(kw_en) >= 1
            assert kw_en[0].document_id == doc_id
            assert kw_en[0].page == 2

            # 3. Hinglish (Latin-script) query cannot keyword-match Devanagari text
            kw_hinglish = await search_keyword(session, "ladli behna yojana", top_k=5)
            assert all(c.document_id != doc_id for c in kw_hinglish)

            # 4. Vector mode preserves cosine similarity behaviour
            vec_res = await retrieve_chunks(
                session,
                "ladli behna",
                top_k=2,
                mode="vector",
                embedder=mock_embedder,
            )
            assert len(vec_res) >= 1
            assert vec_res[0].score == pytest.approx(1.0, abs=1e-4)

            # 5. Hybrid mode fuses vector and keyword with RRF (k=60)
            hyb_res = await retrieve_chunks(
                session,
                f"लाड़ली बहना योजना {marker_hi}",
                top_k=2,
                mode="hybrid",
                candidate_pool=5,
                embedder=mock_embedder,
            )
            assert len(hyb_res) >= 1
            assert hyb_res[0].score > 0
    finally:
        async with session_factory() as session:
            await session.execute(delete(Document).where(Document.id == doc_id))
            await session.commit()
        await engine.dispose()
