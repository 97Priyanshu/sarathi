"""Tests for scripts.draft_eval_questions."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from scripts.draft_eval_questions import (
    SampledChunk,
    build_draft_prompt,
    draft_questions_for_chunks,
    sample_chunks_across_documents,
    write_drafts_jsonl,
)


def _make_chunk(doc_id: uuid.UUID, file_name: str, page: int) -> SampledChunk:
    return SampledChunk(
        chunk_id=uuid.uuid4(),
        document_id=doc_id,
        file_name=file_name,
        title=f"Title for {file_name}",
        scheme="test_scheme",
        page_number=page,
        text="Eligible beneficiaries receive financial assistance directly in their bank account.",
    )


def test_sample_chunks_across_documents_spreads_evenly() -> None:
    """Round-robin sampling covers all documents before taking duplicates."""
    doc_a = uuid.uuid4()
    doc_b = uuid.uuid4()
    doc_c = uuid.uuid4()
    chunks = [
        _make_chunk(doc_a, "a.pdf", 1),
        _make_chunk(doc_a, "a.pdf", 2),
        _make_chunk(doc_b, "b.pdf", 1),
        _make_chunk(doc_b, "b.pdf", 2),
        _make_chunk(doc_c, "c.pdf", 1),
    ]

    sampled = sample_chunks_across_documents(chunks, count=3, seed=7)
    assert len(sampled) == 3
    assert {c.document_id for c in sampled} == {doc_a, doc_b, doc_c}


def test_build_draft_prompt_requires_paraphrase_and_page_number() -> None:
    """Prompt explicitly asks for paraphrased questions, language, and page number."""
    chunk = _make_chunk(uuid.uuid4(), "scheme.pdf", 4)
    prompt = build_draft_prompt(chunk, "hinglish")
    assert "paraphrase" in prompt.lower()
    assert "do not copy" in prompt.lower()
    assert "Page number: 4" in prompt
    assert "hinglish" in prompt.lower()


async def test_draft_questions_for_chunks_and_write_jsonl(tmp_path: Path) -> None:
    """draft_questions_for_chunks cycles languages and writes valid JSONL drafts."""
    chunks = [
        _make_chunk(uuid.uuid4(), "a.pdf", 1),
        _make_chunk(uuid.uuid4(), "b.pdf", 2),
        _make_chunk(uuid.uuid4(), "c.pdf", 3),
    ]

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        SimpleNamespace(
            text=json.dumps(
                {
                    "question": "सहायता राशि कितनी है?",
                    "reference_answer": "निर्धारित राशि।",
                    "page_number": 1,
                    "notes": "check eligibility",
                }
            )
        ),
        SimpleNamespace(
            text=json.dumps(
                {
                    "question": "How is the benefit transferred?",
                    "reference_answer": "Directly to the bank account.",
                    "page_number": 2,
                    "notes": "dbt",
                }
            )
        ),
        SimpleNamespace(
            text=json.dumps(
                {
                    "question": "Paisa bank khate me kaise aata hai?",
                    "reference_answer": "Seedha bank account me.",
                    "page_number": 3,
                    "notes": "hinglish draft",
                }
            )
        ),
    ]

    drafts = await draft_questions_for_chunks(chunks, client=mock_client, model="gemini-test")
    assert [d["language"] for d in drafts] == ["hi", "en", "hinglish"]
    assert drafts[1]["gold_file_names"] == ["b.pdf"]
    assert drafts[1]["gold_pages"] == [2]

    out_path = tmp_path / "drafts.jsonl"
    write_drafts_jsonl(drafts, out_path)
    lines = out_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    assert json.loads(lines[0])["id"] == "draft_001"
