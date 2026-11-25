"""Tests for Gemini embedding client with mocked API/HTTP and DB caching."""

from __future__ import annotations

import math
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from google.genai import errors as genai_errors
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.core.config import get_settings
from app.db.models import EMBEDDING_DIM, EmbeddingCache
from app.ingest.embed import GeminiEmbedder, compute_text_hash, l2_normalize


def test_l2_normalize() -> None:
    """L2 normalization produces unit-length vectors and handles zero vectors."""
    vec = l2_normalize([3.0, 4.0])
    assert vec == pytest.approx([0.6, 0.8])
    assert math.isclose(sum(x * x for x in vec), 1.0)
    assert l2_normalize([0.0, 0.0]) == [0.0, 0.0]


def test_embed_batch_retries_on_429_and_5xx_and_normalizes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """embed_batch retries on 429/503, passes config, and L2-normalizes output."""
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda _: None)

    mock_client = MagicMock()
    err_429 = genai_errors.APIError(429, {"error": {"message": "rate limited"}})
    err_503 = genai_errors.APIError(503, {"error": {"message": "unavailable"}})

    raw_vec_1 = [3.0, 4.0] + [0.0] * (EMBEDDING_DIM - 2)
    raw_vec_2 = [0.0, 5.0] + [0.0] * (EMBEDDING_DIM - 2)
    ok_response = SimpleNamespace(
        embeddings=[
            SimpleNamespace(values=raw_vec_1),
            SimpleNamespace(values=raw_vec_2),
        ]
    )

    mock_client.models.embed_content.side_effect = [err_429, err_503, ok_response]

    embedder = GeminiEmbedder(client=mock_client, model="gemini-embedding-001", dim=EMBEDDING_DIM)
    vectors = embedder.embed_batch(["hello", "world"])

    assert mock_client.models.embed_content.call_count == 3
    _, kwargs = mock_client.models.embed_content.call_args
    assert kwargs["model"] == "gemini-embedding-001"
    assert kwargs["contents"] == ["hello", "world"]
    assert kwargs["config"].task_type == "RETRIEVAL_DOCUMENT"
    assert kwargs["config"].output_dimensionality == EMBEDDING_DIM

    assert len(vectors) == 2
    assert math.isclose(sum(x * x for x in vectors[0]), 1.0, rel_tol=1e-6)
    assert vectors[0][:2] == pytest.approx([0.6, 0.8])
    assert vectors[1][:2] == pytest.approx([0.0, 1.0])


async def test_embed_texts_uses_embedding_cache() -> None:
    """Second run for the same text reuses embedding_cache with 0 new API calls."""
    settings = get_settings()
    engine = create_async_engine(settings.DATABASE_URL, poolclass=NullPool)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    unique_text_1 = f"Sarathi test chunk one {uuid.uuid4().hex}"
    unique_text_2 = f"Sarathi test chunk two {uuid.uuid4().hex}"
    hashes = [compute_text_hash(unique_text_1), compute_text_hash(unique_text_2)]

    mock_client = MagicMock()
    raw_vec = [1.0] + [0.0] * (EMBEDDING_DIM - 1)
    mock_client.models.embed_content.return_value = SimpleNamespace(
        embeddings=[
            SimpleNamespace(values=raw_vec),
            SimpleNamespace(values=raw_vec),
        ]
    )

    embedder = GeminiEmbedder(
        client=mock_client,
        model="test-embed-model",
        dim=EMBEDDING_DIM,
        batch_size=10,
    )

    try:
        async with session_factory() as session:
            first = await embedder.embed_texts(session, [unique_text_1, unique_text_2])
            await session.commit()
            assert first.new_count == 2
            assert first.reused_count == 0
            assert mock_client.models.embed_content.call_count == 1

        async with session_factory() as session:
            second = await embedder.embed_texts(session, [unique_text_1, unique_text_2])
            assert second.new_count == 0
            assert second.reused_count == 2
            assert mock_client.models.embed_content.call_count == 1
            assert second.vectors == first.vectors

        async with session_factory() as session:
            await session.execute(
                delete(EmbeddingCache).where(
                    EmbeddingCache.text_hash.in_(hashes),
                    EmbeddingCache.model == "test-embed-model",
                )
            )
            await session.commit()
    finally:
        await engine.dispose()
