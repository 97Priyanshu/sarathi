"""Integration tests for /chat and /chat/stream with mocked Gemini calls."""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.api.chat import get_embedder, get_llm, get_rewriter
from app.core.config import get_settings
from app.db.models import EMBEDDING_DIM, Chunk, Document, QueryLog
from app.db.session import get_db
from app.ingest.embed import GeminiEmbedder, compute_text_hash
from app.llm.gemini import GeminiLLM
from app.main import app
from app.retrieval.rewrite import QueryRewriter


def _parse_sse(raw: str) -> list[tuple[str, dict[str, object]]]:
    """Parse SSE text into a list of (event_name, json_data) tuples."""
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


async def _seed_test_chunk(
    session_factory: async_sessionmaker[AsyncSession],
) -> tuple[uuid.UUID, uuid.UUID]:
    """Insert a temporary Document and Chunk with a unit vector along axis 0."""
    doc_id = uuid.uuid4()
    chunk_id = uuid.uuid4()
    vec = [1.0] + [0.0] * (EMBEDDING_DIM - 1)
    text = f"Sarathi test scheme benefit Rs 1500 per month {doc_id.hex}."
    async with session_factory() as session:
        doc = Document(
            id=doc_id,
            title="Test Scheme Guidelines",
            scheme="test_scheme",
            language="en",
            source_url="https://example.gov.in/test-scheme.pdf",
            file_name=f"test_{doc_id.hex}.pdf",
            file_hash=uuid.uuid4().hex + uuid.uuid4().hex,
            status="ingested",
        )
        chunk = Chunk(
            id=chunk_id,
            document_id=doc_id,
            page_number=4,
            chunk_index=0,
            text=text,
            text_hash=compute_text_hash(text),
            char_count=len(text),
            embedding=vec,
        )
        session.add_all([doc, chunk])
        await session.commit()
    return doc_id, chunk_id


async def test_chat_endpoint_returns_cited_answer_and_logs() -> None:
    """POST /chat returns cited answer, sources, and writes a query_logs row."""
    settings = get_settings()
    engine = create_async_engine(settings.DATABASE_URL, poolclass=NullPool)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    doc_id, _ = await _seed_test_chunk(session_factory)
    question = f"What is the benefit of test scheme {uuid.uuid4().hex}?"

    mock_embedder = MagicMock(spec=GeminiEmbedder)
    mock_embedder.embed_batch.return_value = [[1.0] + [0.0] * (EMBEDDING_DIM - 1)]

    class FakeLLM(GeminiLLM):
        def __init__(self) -> None:
            pass

        async def stream_answer(self, question: str, chunks: object) -> AsyncIterator[str]:
            yield "Beneficiaries receive Rs 1500 per month "
            yield "[1]."

    async def override_db() -> AsyncIterator[AsyncSession]:
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_embedder] = lambda: mock_embedder
    app.dependency_overrides[get_llm] = lambda: FakeLLM()

    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post("/chat", json={"question": question, "top_k": 1})

        assert resp.status_code == 200
        body = resp.json()
        assert body["abstained"] is False
        assert body["answer"] == "Beneficiaries receive Rs 1500 per month [1]."
        assert len(body["sources"]) == 1
        assert body["sources"][0]["index"] == 1
        assert body["sources"][0]["title"] == "Test Scheme Guidelines"
        assert body["sources"][0]["page"] == 4
        assert "Rs 1500 per month" in body["sources"][0]["passage"]
        assert body["sources"][0]["source_url"] == "https://example.gov.in/test-scheme.pdf"

        async with session_factory() as session:
            log = (
                await session.execute(select(QueryLog).where(QueryLog.question == question))
            ).scalar_one()
            assert log.abstained is False
            assert log.answer == body["answer"]
            assert len(log.retrieved_chunk_ids) == 1
            assert log.latency_ms["retrieval_ms"] >= 0
            assert log.latency_ms["rerank_ms"] >= 0
            assert log.latency_ms["llm_first_token_ms"] >= 0
    finally:
        app.dependency_overrides.clear()
        async with session_factory() as session:
            await session.execute(delete(QueryLog).where(QueryLog.question == question))
            await session.execute(delete(Document).where(Document.id == doc_id))
            await session.commit()
        await engine.dispose()


async def test_chat_stream_sse_events_and_logs() -> None:
    """POST /chat/stream emits sources, token(s), and done SSE events in order."""
    settings = get_settings()
    engine = create_async_engine(settings.DATABASE_URL, poolclass=NullPool)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    doc_id, _ = await _seed_test_chunk(session_factory)
    question = f"Stream test scheme benefit {uuid.uuid4().hex}?"

    mock_embedder = MagicMock(spec=GeminiEmbedder)
    mock_embedder.embed_batch.return_value = [[1.0] + [0.0] * (EMBEDDING_DIM - 1)]

    class FakeLLM(GeminiLLM):
        def __init__(self) -> None:
            pass

        async def stream_answer(self, question: str, chunks: object) -> AsyncIterator[str]:
            yield "Rs 1500 "
            yield "[1]."

    async def override_db() -> AsyncIterator[AsyncSession]:
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_embedder] = lambda: mock_embedder
    app.dependency_overrides[get_llm] = lambda: FakeLLM()

    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post("/chat/stream", json={"question": question, "top_k": 1})

        assert resp.status_code == 200
        events = _parse_sse(resp.text)
        assert [name for name, _ in events] == ["sources", "token", "token", "done"]
        assert events[0][1]["abstained"] is False
        assert len(events[0][1]["sources"]) == 1  # type: ignore[arg-type]
        assert events[1][1]["token"] == "Rs 1500 "
        assert events[2][1]["token"] == "[1]."
        assert events[3][1]["abstained"] is False

        async with session_factory() as session:
            log = (
                await session.execute(select(QueryLog).where(QueryLog.question == question))
            ).scalar_one()
            assert log.answer == "Rs 1500 [1]."
            assert log.abstained is False
    finally:
        app.dependency_overrides.clear()
        async with session_factory() as session:
            await session.execute(delete(QueryLog).where(QueryLog.question == question))
            await session.execute(delete(Document).where(Document.id == doc_id))
            await session.commit()
        await engine.dispose()


async def test_chat_abstains_without_llm_call_on_low_score() -> None:
    """Unrelated question with score < MIN_SCORE skips the LLM and returns 'I don't know'."""
    settings = get_settings()
    engine = create_async_engine(settings.DATABASE_URL, poolclass=NullPool)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    doc_id, _ = await _seed_test_chunk(session_factory)
    question = f"What is the capital of Mars {uuid.uuid4().hex}?"

    # Orthogonal vector -> cosine similarity ~0.0 (< MIN_SCORE)
    mock_embedder = MagicMock(spec=GeminiEmbedder)
    mock_embedder.embed_batch.return_value = [[0.0, 1.0] + [0.0] * (EMBEDDING_DIM - 2)]

    llm_called = False

    class FailIfCalledLLM(GeminiLLM):
        def __init__(self) -> None:
            pass

        async def stream_answer(self, question: str, chunks: object) -> AsyncIterator[str]:
            nonlocal llm_called
            llm_called = True
            raise AssertionError("LLM should not be called when abstaining")
            yield ""  # pragma: no cover

    async def override_db() -> AsyncIterator[AsyncSession]:
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_embedder] = lambda: mock_embedder
    app.dependency_overrides[get_llm] = lambda: FailIfCalledLLM()

    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post("/chat", json={"question": question, "top_k": 1})

        assert resp.status_code == 200
        body = resp.json()
        assert llm_called is False
        assert body["abstained"] is True
        assert body["sources"] == []
        assert "I don't know" in body["answer"]

        async with session_factory() as session:
            log = (
                await session.execute(select(QueryLog).where(QueryLog.question == question))
            ).scalar_one()
            assert log.abstained is True
            assert log.latency_ms["llm_first_token_ms"] is None
    finally:
        app.dependency_overrides.clear()
        async with session_factory() as session:
            await session.execute(delete(QueryLog).where(QueryLog.question == question))
            await session.execute(delete(Document).where(Document.id == doc_id))
            await session.commit()
        await engine.dispose()


async def test_chat_rejects_invalid_citations() -> None:
    """Citations referencing non-existent source indices are rejected."""
    settings = get_settings()
    engine = create_async_engine(settings.DATABASE_URL, poolclass=NullPool)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    doc_id, _ = await _seed_test_chunk(session_factory)
    question = f"Invalid citation check {uuid.uuid4().hex}?"

    mock_embedder = MagicMock(spec=GeminiEmbedder)
    mock_embedder.embed_batch.return_value = [[1.0] + [0.0] * (EMBEDDING_DIM - 1)]

    class BadCitationLLM(GeminiLLM):
        def __init__(self) -> None:
            pass

        async def stream_answer(self, question: str, chunks: object) -> AsyncIterator[str]:
            yield "Unsupported claim [99]."

    async def override_db() -> AsyncIterator[AsyncSession]:
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_embedder] = lambda: mock_embedder
    app.dependency_overrides[get_llm] = lambda: BadCitationLLM()

    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post("/chat", json={"question": question, "top_k": 1})
            assert resp.status_code == 502

            stream_resp = await client.post("/chat/stream", json={"question": question, "top_k": 1})
            assert stream_resp.status_code == 200
            events = _parse_sse(stream_resp.text)
            assert events[-1][0] == "error"
    finally:
        app.dependency_overrides.clear()
        async with session_factory() as session:
            await session.execute(delete(Document).where(Document.id == doc_id))
            await session.commit()
        await engine.dispose()


async def test_chat_followup_with_history_retrieves_scheme_doc() -> None:
    """Follow-up 'isme kitna paisa milta hai?' with history rewrites and retrieves the scheme."""
    settings = get_settings()
    engine = create_async_engine(settings.DATABASE_URL, poolclass=NullPool)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    doc_id, _ = await _seed_test_chunk(session_factory)
    question = f"isme kitna paisa milta hai? {uuid.uuid4().hex}"

    # 8 turns sent; backend should slice to the last 6 turns.
    history = [
        {"role": "user", "content": "oldest turn 1 should be dropped"},
        {"role": "assistant", "content": "oldest turn 2 should be dropped"},
        {"role": "user", "content": "Ladli Behna Yojana kya hai?"},
        {"role": "assistant", "content": "Yeh Madhya Pradesh ki mahila kalyan yojana hai."},
        {"role": "user", "content": "Kaun apply kar sakta hai?"},
        {"role": "assistant", "content": "21 se 60 varsh ki mahilayein."},
        {"role": "user", "content": "Documents kya lagte hain?"},
        {"role": "assistant", "content": "Samagra ID aur Aadhaar card."},
    ]

    rewrite_payload = {
        "standalone_question": "Ladli Behna Yojana mein kitna paisa milta hai?",
        "variants": [
            "लाड़ली बहना योजना में कितना पैसा मिलता है?",
            "How much money is given under Ladli Behna Yojana?",
        ],
    }
    mock_generate = AsyncMock(return_value=SimpleNamespace(text=json.dumps(rewrite_payload)))
    mock_genai_client = MagicMock()
    mock_genai_client.aio.models.generate_content = mock_generate
    rewriter = QueryRewriter(client=mock_genai_client)

    def _embed_side_effect(texts: list[str]) -> list[list[float]]:
        vec_match = [1.0] + [0.0] * (EMBEDDING_DIM - 1)
        vec_miss = [0.0, 1.0] + [0.0] * (EMBEDDING_DIM - 2)
        out: list[list[float]] = []
        for t in texts:
            if "Ladli Behna" in t or "लाड़ली बहना" in t:
                out.append(vec_match)
            else:
                out.append(vec_miss)
        return out

    mock_embedder = MagicMock(spec=GeminiEmbedder)
    mock_embedder.embed_batch.side_effect = _embed_side_effect

    seen_llm_questions: list[str] = []

    class FakeLLM(GeminiLLM):
        def __init__(self) -> None:
            pass

        async def stream_answer(self, q: str, chunks: object) -> AsyncIterator[str]:
            seen_llm_questions.append(q)
            yield "Beneficiaries receive Rs 1500 per month [1]."

    async def override_db() -> AsyncIterator[AsyncSession]:
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_embedder] = lambda: mock_embedder
    app.dependency_overrides[get_llm] = lambda: FakeLLM()
    app.dependency_overrides[get_rewriter] = lambda: rewriter

    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/chat",
                json={"question": question, "top_k": 1, "history": history},
            )

        assert resp.status_code == 200
        body = resp.json()
        assert body["abstained"] is False
        assert body["answer"] == "Beneficiaries receive Rs 1500 per month [1]."
        assert len(body["sources"]) == 1
        assert body["sources"][0]["title"] == "Test Scheme Guidelines"
        assert seen_llm_questions == ["Ladli Behna Yojana mein kitna paisa milta hai?"]

        prompt_sent = mock_generate.call_args.kwargs["contents"]
        assert "oldest turn 1 should be dropped" not in prompt_sent
        assert "oldest turn 2 should be dropped" not in prompt_sent
        assert "Ladli Behna Yojana kya hai?" in prompt_sent
    finally:
        app.dependency_overrides.clear()
        async with session_factory() as session:
            await session.execute(delete(QueryLog).where(QueryLog.question == question))
            await session.execute(delete(Document).where(Document.id == doc_id))
            await session.commit()
        await engine.dispose()
