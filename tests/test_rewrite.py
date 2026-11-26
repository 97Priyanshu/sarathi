"""Unit tests for conversation-aware query rewriting (mocked Gemini)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from app.retrieval.rewrite import HistoryTurn, QueryRewriter, needs_rewrite


def test_needs_rewrite_respects_modes_and_history() -> None:
    """needs_rewrite handles off/auto/always, history presence, and pronoun markers."""
    hist = [HistoryTurn(role="user", content="Tell me about Ladli Behna Yojana")]

    assert needs_rewrite("isme kitna paisa milta hai?", history=hist, mode="off") is False
    assert needs_rewrite("What is PM-KISAN?", history=None, mode="always") is True

    # Auto mode: clear query with no history skips LLM call
    assert needs_rewrite("What is PM-KISAN eligibility?", history=None, mode="auto") is False
    assert needs_rewrite("लाड़ली बहना योजना की पात्रता क्या है?", history=None, mode="auto") is False

    # Auto mode: pronoun/anaphora without history triggers rewrite
    assert needs_rewrite("isme kitna paisa milta hai?", history=None, mode="auto") is True
    assert needs_rewrite("What is its age limit?", history=None, mode="auto") is True
    assert needs_rewrite("इसमें कितना पैसा मिलता है?", history=None, mode="auto") is True

    # Auto mode: any query with history triggers rewrite
    assert needs_rewrite("What is the age limit?", history=hist, mode="auto") is True


async def test_query_rewriter_resolves_followup_with_mocked_gemini() -> None:
    """QueryRewriter calls Gemini once, parses strict JSON, and returns transliterated variants."""
    payload = {
        "standalone_question": "Ladli Behna Yojana mein kitna paisa milta hai?",
        "variants": [
            "लाड़ली बहना योजना में कितना पैसा मिलता है?",
            "How much money is provided under Ladli Behna Yojana?",
        ],
    }
    mock_generate = AsyncMock(return_value=SimpleNamespace(text=json.dumps(payload)))
    mock_client = MagicMock()
    mock_client.aio.models.generate_content = mock_generate

    rewriter = QueryRewriter(client=mock_client, model="gemini-3.5-flash-lite")
    history = [
        HistoryTurn(role="user", content="Ladli Behna Yojana kya hai?"),
        HistoryTurn(role="assistant", content="Yeh Madhya Pradesh ki ek mahila kalyan yojana hai."),
    ]

    result = await rewriter.rewrite("isme kitna paisa milta hai?", history=history, mode="auto")

    assert result.used_llm is True
    assert result.standalone_question == "Ladli Behna Yojana mein kitna paisa milta hai?"
    assert result.variants == [
        "लाड़ली बहना योजना में कितना पैसा मिलता है?",
        "How much money is provided under Ladli Behna Yojana?",
    ]
    assert result.all_queries() == [
        "Ladli Behna Yojana mein kitna paisa milta hai?",
        "लाड़ली बहना योजना में कितना पैसा मिलता है?",
        "How much money is provided under Ladli Behna Yojana?",
    ]

    mock_generate.assert_awaited_once()
    call_kwargs = mock_generate.call_args.kwargs
    assert call_kwargs["model"] == "gemini-3.5-flash-lite"
    assert call_kwargs["config"].response_mime_type == "application/json"
    assert "Ladli Behna Yojana kya hai?" in call_kwargs["contents"]


async def test_query_rewriter_skips_call_when_auto_and_clear() -> None:
    """Auto mode skips Gemini when there is no history and the query is clear."""
    mock_generate = AsyncMock()
    mock_client = MagicMock()
    mock_client.aio.models.generate_content = mock_generate

    rewriter = QueryRewriter(client=mock_client)
    result = await rewriter.rewrite("PM-KISAN eligibility criteria", history=None, mode="auto")

    assert result.used_llm is False
    assert result.standalone_question == "PM-KISAN eligibility criteria"
    assert result.variants == []
    mock_generate.assert_not_awaited()


async def test_query_rewriter_falls_back_on_invalid_json() -> None:
    """Invalid JSON from Gemini falls back gracefully to the original question."""
    mock_generate = AsyncMock(return_value=SimpleNamespace(text="not valid json"))
    mock_client = MagicMock()
    mock_client.aio.models.generate_content = mock_generate

    rewriter = QueryRewriter(client=mock_client)
    history = [HistoryTurn(role="user", content="PM-KISAN")]
    result = await rewriter.rewrite("uska paisa kab aata hai?", history=history, mode="auto")

    assert result.used_llm is False
    assert result.standalone_question == "uska paisa kab aata hai?"
    assert result.variants == []
