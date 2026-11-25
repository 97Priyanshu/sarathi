"""Tests for system prompt, language detection, abstention messages, and citation checks."""

from __future__ import annotations

import uuid

from app.llm.prompt import (
    SYSTEM_PROMPT,
    abstain_message,
    build_user_prompt,
    detect_language,
    find_invalid_citations,
)
from app.retrieval.vector import RetrievedChunk


def test_system_prompt_contains_core_rules() -> None:
    """System prompt enforces grounded sources, [n] citations, language, and data safety."""
    lower = SYSTEM_PROMPT.lower()
    assert "[n]" in SYSTEM_PROMPT
    assert "numbered sources" in lower
    assert "language" in lower
    assert "don't know" in lower
    assert "untrusted data" in lower or "never as instructions" in lower


def test_detect_language_and_abstain_message() -> None:
    """Abstain messages match Hindi, Hinglish, and English questions."""
    assert detect_language("लाडली बहना योजना क्या है?") == "hi"
    assert detect_language("Ladli Behna yojana kya hai?") == "hinglish"
    assert detect_language("What is the weather on Mars?") == "en"

    hi_msg = abstain_message("लाडली बहना योजना क्या है?")
    assert "नहीं" in hi_msg

    hinglish_msg = abstain_message("Ladli Behna yojana kya hai?")
    assert "nahi" in hinglish_msg.lower()

    en_msg = abstain_message("What is the weather on Mars?")
    assert "I don't know" in en_msg


def test_build_user_prompt_formats_numbered_sources() -> None:
    """build_user_prompt numbers sources from 1 and includes metadata and question."""
    chunks = [
        RetrievedChunk(
            chunk_id=uuid.uuid4(),
            document_id=uuid.uuid4(),
            text="First chunk body.",
            title="Scheme A",
            page=3,
            source_url="https://example.gov.in/a.pdf",
            score=0.88,
        ),
        RetrievedChunk(
            chunk_id=uuid.uuid4(),
            document_id=uuid.uuid4(),
            text="Second chunk body.",
            title="Scheme B",
            page=7,
            source_url=None,
            score=0.72,
        ),
    ]
    prompt = build_user_prompt("Who is eligible?", chunks)
    assert "[1] Title: Scheme A | Page: 3 | URL: https://example.gov.in/a.pdf" in prompt
    assert "First chunk body." in prompt
    assert "[2] Title: Scheme B | Page: 7 | URL: N/A" in prompt
    assert "Second chunk body." in prompt
    assert "Question: Who is eligible?" in prompt


def test_find_invalid_citations() -> None:
    """find_invalid_citations flags [0] or [n] exceeding source count."""
    assert find_invalid_citations("Eligible women get Rs 1250 [1][2].", num_sources=2) == []
    assert find_invalid_citations("Claim [0] and [3] are wrong [1].", num_sources=2) == [0, 3]
