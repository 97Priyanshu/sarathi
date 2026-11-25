"""Tests for Gemini streaming LLM client."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from app.llm.gemini import GeminiLLM
from app.llm.prompt import SYSTEM_PROMPT
from app.retrieval.vector import RetrievedChunk


async def _fake_stream() -> AsyncIterator[SimpleNamespace]:
    for part in ["Women aged 21-60 ", "receive Rs 1250 [1]."]:
        yield SimpleNamespace(text=part)


async def test_stream_answer_and_generate_answer() -> None:
    """GeminiLLM streams tokens using LLM_MODEL and SYSTEM_PROMPT."""
    mock_client = MagicMock()
    mock_client.aio.models.generate_content_stream = AsyncMock(
        side_effect=lambda **_: _fake_stream()
    )

    chunk = RetrievedChunk(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        text="Women aged 21-60 receive Rs 1250 per month.",
        title="Ladli Behna",
        page=1,
        source_url="https://example.gov.in/lb.pdf",
        score=0.91,
    )
    llm = GeminiLLM(client=mock_client, model="gemini-3.5-flash-lite")

    tokens = [t async for t in llm.stream_answer("Who is eligible?", [chunk])]
    assert tokens == ["Women aged 21-60 ", "receive Rs 1250 [1]."]

    full = await llm.generate_answer("Who is eligible?", [chunk])
    assert full == "Women aged 21-60 receive Rs 1250 [1]."

    _, kwargs = mock_client.aio.models.generate_content_stream.call_args
    assert kwargs["model"] == "gemini-3.5-flash-lite"
    assert kwargs["config"].system_instruction == SYSTEM_PROMPT
