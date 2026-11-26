"""Tests for post-retrieval rerankers, abstention thresholds, and rerank timings."""

from __future__ import annotations

import json
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from app.core.config import get_settings
from app.retrieval.rerank import (
    COHERE_RERANK_URL,
    CohereReranker,
    GeminiLLMReranker,
    NoopReranker,
    get_reranker,
)
from app.retrieval.search import retrieve_and_rerank
from app.retrieval.vector import RetrievedChunk, should_abstain


def _chunk(text: str, score: float = 0.5, page: int = 1) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        text=text,
        title="Test Scheme",
        page=page,
        source_url="https://example.gov.in/doc.pdf",
        score=score,
        file_name="doc.pdf",
    )


async def test_noop_reranker_preserves_order_and_slices() -> None:
    """NoopReranker returns top_k chunks in original order with original scores."""
    chunks = [_chunk("a", 0.9), _chunk("b", 0.7), _chunk("c", 0.4)]
    reranker = NoopReranker()
    out = await reranker.rerank("query", chunks, top_k=2)
    assert [c.text for c in out] == ["a", "b"]
    assert [c.score for c in out] == [0.9, 0.7]


async def test_cohere_reranker_mocked_http() -> None:
    """CohereReranker posts to /v2/rerank and reorders chunks by relevance_score."""
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 2, "relevance_score": 0.94},
                    {"index": 0, "relevance_score": 0.61},
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    chunks = [_chunk("first", 0.8), _chunk("second", 0.7), _chunk("third", 0.3)]

    async with httpx.AsyncClient(transport=transport) as client:
        reranker = CohereReranker(api_key="test-cohere-key", model="rerank-v3.5", client=client)
        out = await reranker.rerank("What is the benefit?", chunks, top_k=2)

    assert captured["url"] == COHERE_RERANK_URL
    assert captured["auth"] == "Bearer test-cohere-key"
    assert captured["body"] == {
        "model": "rerank-v3.5",
        "query": "What is the benefit?",
        "documents": ["first", "second", "third"],
        "top_n": 2,
    }
    assert [c.text for c in out] == ["third", "first"]
    assert out[0].score == pytest.approx(0.94)
    assert out[1].score == pytest.approx(0.61)


async def test_cohere_reranker_requires_api_key_and_raises_on_http_error() -> None:
    """CohereReranker validates api_key and propagates HTTP status errors."""
    chunks = [_chunk("first")]
    no_key = CohereReranker(api_key="")
    with pytest.raises(ValueError, match="COHERE_API_KEY"):
        await no_key.rerank("q", chunks, top_k=1)

    transport = httpx.MockTransport(lambda _req: httpx.Response(500, json={"error": "boom"}))
    async with httpx.AsyncClient(transport=transport) as client:
        reranker = CohereReranker(api_key="k", client=client)
        with pytest.raises(httpx.HTTPStatusError):
            await reranker.rerank("q", chunks, top_k=1)


async def test_llm_reranker_scores_in_one_call_and_normalizes() -> None:
    """GeminiLLMReranker scores all passages in one JSON call and normalizes 0-10 to 0-1."""
    mock_client = MagicMock()
    payload = json.dumps(
        {"scores": [{"index": 0, "score": 2}, {"index": 1, "score": 9}, {"index": 2, "score": 6}]}
    )
    mock_client.aio.models.generate_content = AsyncMock(
        return_value=SimpleNamespace(text=payload)
    )
    chunks = [_chunk("low", 0.9), _chunk("best", 0.2), _chunk("mid", 0.5)]
    reranker = GeminiLLMReranker(client=mock_client, model="gemini-3.5-flash-lite")

    out = await reranker.rerank("eligibility?", chunks, top_k=2)

    assert mock_client.aio.models.generate_content.await_count == 1
    _, kwargs = mock_client.aio.models.generate_content.await_args
    assert kwargs["config"].response_mime_type == "application/json"
    assert [c.text for c in out] == ["best", "mid"]
    assert out[0].score == pytest.approx(0.9)
    assert out[1].score == pytest.approx(0.6)


async def test_llm_reranker_falls_back_to_original_order_on_parse_failure() -> None:
    """GeminiLLMReranker falls back to original order when JSON parsing fails."""
    mock_client = MagicMock()
    mock_client.aio.models.generate_content = AsyncMock(
        return_value=SimpleNamespace(text="not valid json at all")
    )
    chunks = [_chunk("first", 0.8), _chunk("second", 0.6), _chunk("third", 0.4)]
    reranker = GeminiLLMReranker(client=mock_client, model="gemini-3.5-flash-lite")

    out = await reranker.rerank("eligibility?", chunks, top_k=2)

    assert [c.text for c in out] == ["first", "second"]
    assert [c.score for c in out] == [0.8, 0.6]


def test_get_reranker_factory() -> None:
    """get_reranker instantiates none, cohere, llm, and rejects unknown modes."""
    assert isinstance(get_reranker("none"), NoopReranker)
    assert isinstance(get_reranker("cohere"), CohereReranker)
    assert isinstance(get_reranker("llm"), GeminiLLMReranker)
    with pytest.raises(ValueError, match="Unsupported RERANKER"):
        get_reranker("invalid")  # type: ignore[arg-type]


def test_should_abstain_uses_separate_vector_and_rerank_thresholds() -> None:
    """should_abstain switches between MIN_VECTOR_SCORE and MIN_RERANK_SCORE."""
    settings = get_settings()
    chunk = _chunk("passage", score=0.32)

    with (
        patch.object(settings, "MIN_VECTOR_SCORE", 0.35),
        patch.object(settings, "MIN_RERANK_SCORE", 0.30),
    ):
        assert should_abstain([chunk], reranker_active=False) is True
        assert should_abstain([chunk], reranker_active=True) is False


async def test_retrieve_and_rerank_uses_candidate_pool_and_top_k() -> None:
    """retrieve_and_rerank retrieves RERANK_CANDIDATES, reranks, and returns RERANK_TOP_K."""
    candidates = [_chunk(f"c{i}", score=0.5) for i in range(6)]
    mock_retrieve = AsyncMock(return_value=candidates)
    mock_reranker = MagicMock()
    mock_reranker.rerank = AsyncMock(
        return_value=[_chunk("c4", score=0.95), _chunk("c1", score=0.82)]
    )

    settings = get_settings()
    with (
        patch("app.retrieval.search._retrieve_candidates", mock_retrieve),
        patch.object(settings, "RERANK_CANDIDATES", 20),
        patch.object(settings, "RERANK_TOP_K", 2),
    ):
        res = await retrieve_and_rerank(
            MagicMock(),
            "What is the benefit?",
            mode="hybrid",
            reranker=mock_reranker,
        )

    assert mock_retrieve.await_args.kwargs["k"] == 20
    assert mock_reranker.rerank.await_args.kwargs["top_k"] == 2
    assert len(res.chunks) == 2
    assert res.reranker_active is True
    assert res.rerank_ms >= 0.0
