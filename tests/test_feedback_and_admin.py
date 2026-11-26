"""Integration tests for /feedback, /admin/stats, /admin/weak-answers, and query_logs."""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from unittest.mock import MagicMock

from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.api.chat import get_embedder, get_llm
from app.core.config import get_settings
from app.db.models import EMBEDDING_DIM, Chunk, Document, QueryLog
from app.db.session import get_db
from app.ingest.embed import GeminiEmbedder, compute_text_hash
from app.llm.gemini import GeminiLLM, TokenUsage
from app.main import app


def _parse_sse(raw: str) -> list[tuple[str, dict[str, object]]]:
    events: list[tuple[str, dict[str, object]]] = []
    for block in raw.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_line = ""
        for line in block.splitlines():
            if line.startswith("event: "):
                event_name = line[len("event: ") :]
            elif line.startswith("data: "):
                data_line = line[len("data: ") :]
        events.append((event_name, json.loads(data_line)))
    return events


async def _seed_chunk(
    session_factory: async_sessionmaker[AsyncSession],
) -> tuple[uuid.UUID, uuid.UUID]:
    doc_id = uuid.uuid4()
    chunk_id = uuid.uuid4()
    vec = [1.0] + [0.0] * (EMBEDDING_DIM - 1)
    text = f"Feedback test scheme eligibility details {doc_id.hex}."
    async with session_factory() as session:
        doc = Document(
            id=doc_id,
            title="Feedback Test Scheme",
            scheme="feedback_test",
            language="en",
            source_url="https://example.gov.in/feedback-test.pdf",
            file_name=f"fb_{doc_id.hex}.pdf",
            file_hash=uuid.uuid4().hex + uuid.uuid4().hex,
            status="ingested",
        )
        chunk = Chunk(
            id=chunk_id,
            document_id=doc_id,
            page_number=2,
            chunk_index=0,
            text=text,
            text_hash=compute_text_hash(text),
            char_count=len(text),
            embedding=vec,
        )
        session.add_all([doc, chunk])
        await session.commit()
    return doc_id, chunk_id


async def test_feedback_and_admin_weak_answers_flow(monkeypatch: object) -> None:
    """Thumbs-down on a streamed answer appears in /admin/weak-answers with its sources."""
    settings = get_settings()
    monkeypatch.setattr(settings, "ADMIN_TOKEN", "secret-admin-token")  # type: ignore[attr-defined]

    engine = create_async_engine(settings.DATABASE_URL, poolclass=NullPool)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    doc_id, chunk_id = await _seed_chunk(session_factory)
    question = f"Feedback flow question {uuid.uuid4().hex}?"

    mock_embedder = MagicMock(spec=GeminiEmbedder)
    mock_embedder.model = "gemini-embedding-001"
    mock_embedder.embed_batch.return_value = [[1.0] + [0.0] * (EMBEDDING_DIM - 1)]

    class UsageFakeLLM(GeminiLLM):
        def __init__(self) -> None:
            self.model = "gemini-test-llm"
            self.last_usage = TokenUsage()

        async def stream_answer(self, question: str, chunks: object) -> AsyncIterator[str]:
            self.last_usage = TokenUsage(input_tokens=200, output_tokens=50, total_tokens=250)
            yield "Eligibility details [1]."

    async def override_db() -> AsyncIterator[AsyncSession]:
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_embedder] = lambda: mock_embedder
    app.dependency_overrides[get_llm] = lambda: UsageFakeLLM()

    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            stream_resp = await client.post("/chat/stream", json={"question": question, "top_k": 1})
            assert stream_resp.status_code == 200
            events = _parse_sse(stream_resp.text)
            done_data = dict(events[-1][1])
            query_log_id = str(done_data["query_log_id"])
            assert uuid.UUID(query_log_id)

            # Verify query_logs observability columns
            async with session_factory() as session:
                qlog = (
                    await session.execute(
                        select(QueryLog).where(QueryLog.id == uuid.UUID(query_log_id))
                    )
                ).scalar_one()
                assert "rewrite_ms" in qlog.latency_ms
                assert "retrieval_ms" in qlog.latency_ms
                assert "rerank_ms" in qlog.latency_ms
                assert "llm_first_token_ms" in qlog.latency_ms
                assert "total_ms" in qlog.latency_ms
                assert qlog.models["llm"] == "gemini-test-llm"
                assert qlog.token_counts["input_tokens"] == 200
                assert qlog.token_counts["output_tokens"] == 50
                assert qlog.token_counts["total_tokens"] == 250
                assert qlog.estimated_cost_usd is not None and qlog.estimated_cost_usd > 0
                assert str(chunk_id) in qlog.retrieved_scores

            # Submit thumbs-down feedback with comment
            fb_resp = await client.post(
                "/feedback",
                json={
                    "query_log_id": query_log_id,
                    "rating": "down",
                    "comment": "Missing age limit",
                },
            )
            assert fb_resp.status_code == 201
            fb_body = fb_resp.json()
            assert fb_body["query_log_id"] == query_log_id
            assert fb_body["rating"] == "down"
            assert fb_body["comment"] == "Missing age limit"

            # Admin endpoints reject missing/wrong token
            assert (await client.get("/admin/stats")).status_code == 401
            assert (
                await client.get("/admin/weak-answers", headers={"ADMIN_TOKEN": "wrong"})
            ).status_code == 401

            # Admin stats with valid token
            stats_resp = await client.get(
                "/admin/stats",
                headers={"ADMIN_TOKEN": "secret-admin-token"},
            )
            assert stats_resp.status_code == 200
            stats = stats_resp.json()
            assert stats["total_queries"] >= 1
            assert stats["feedback_counts"]["down"] >= 1
            assert stats["total_tokens"]["total_tokens"] >= 250

            # Admin weak-answers includes the thumbs-down answer with its sources & scores
            weak_resp = await client.get(
                "/admin/weak-answers",
                headers={"ADMIN_TOKEN": "secret-admin-token"},
            )
            assert weak_resp.status_code == 200
            items = weak_resp.json()["items"]
            matched = [item for item in items if item["query_log_id"] == query_log_id]
            assert len(matched) == 1
            entry = matched[0]
            assert entry["question"] == question
            assert entry["answer"] == "Eligibility details [1]."
            assert entry["comment"] == "Missing age limit"
            assert len(entry["chunks"]) == 1
            assert entry["chunks"][0]["chunk_id"] == str(chunk_id)
            assert entry["chunks"][0]["title"] == "Feedback Test Scheme"
            assert entry["chunks"][0]["page"] == 2
            assert entry["chunks"][0]["score"] is not None
    finally:
        app.dependency_overrides.clear()
        async with session_factory() as session:
            await session.execute(delete(QueryLog).where(QueryLog.question == question))
            await session.execute(delete(Document).where(Document.id == doc_id))
            await session.commit()
        await engine.dispose()


async def test_feedback_returns_404_for_unknown_query_log() -> None:
    """POST /feedback returns 404 when query_log_id does not exist."""
    settings = get_settings()
    engine = create_async_engine(settings.DATABASE_URL, poolclass=NullPool)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async def override_db() -> AsyncIterator[AsyncSession]:
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = override_db
    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/feedback",
                json={"query_log_id": str(uuid.uuid4()), "rating": "up"},
            )
        assert resp.status_code == 404
    finally:
        app.dependency_overrides.clear()
        await engine.dispose()
