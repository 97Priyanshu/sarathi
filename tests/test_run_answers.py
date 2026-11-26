"""Tests for eval.run_answers with mocked LLM and judge calls."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.llm.gemini import GeminiLLM, GeneratedAnswer, TokenUsage
from app.retrieval.search import RetrievalResult, RetrievedChunk
from eval.run_answers import (
    GeminiJudge,
    evaluate_answers,
    parse_judge_response,
    resolve_judge_model,
    save_answer_results,
)
from eval.schema import EvalQuestion


def _chunk(file_name: str, page: int, score: float, text: str = "Source fact.") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        text=text,
        title="Scheme Doc",
        page=page,
        source_url="https://example.gov.in/doc.pdf",
        score=score,
        file_name=file_name,
    )


def test_resolve_judge_model_prefers_judge_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """resolve_judge_model uses explicit or configured JUDGE_MODEL over generator model."""
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://u:p@localhost/db")
    monkeypatch.setenv("JUDGE_MODEL", "gemini-2.5-pro")
    from app.core.config import get_settings

    get_settings.cache_clear()
    try:
        assert resolve_judge_model("gemini-3.5-flash-lite") == "gemini-2.5-pro"
        assert resolve_judge_model("gemini-3.5-flash-lite", "gemini-custom") == "gemini-custom"
    finally:
        get_settings.cache_clear()


def test_parse_judge_response_recomputes_faithfulness_from_claims() -> None:
    """parse_judge_response strips fences and computes faithfulness from claim verdicts."""
    raw = """```json
    {
      "claims": [
        {"claim": "Women receive Rs 1500.", "supported": true, "reason": "In [1]."},
        {"claim": "Paid on the 1st.", "supported": false, "reason": "Not in [1]."}
      ],
      "faithfulness": 0.9,
      "faithfulness_reason": "1 of 2 claims supported.",
      "answer_correctness": 0.5,
      "correctness_reason": "Amount is right, date is unsupported.",
      "answer_relevancy": 4,
      "relevancy_reason": "Directly addresses the amount."
    }
    ```"""
    parsed = parse_judge_response(raw)
    assert parsed.faithfulness == pytest.approx(0.5)
    assert parsed.answer_correctness == pytest.approx(0.5)
    assert parsed.answer_relevancy == 4


async def test_gemini_llm_generate_answer_with_usage() -> None:
    """generate_answer_with_usage calls non-streaming generate_content and extracts tokens."""
    mock_client = MagicMock()
    mock_client.aio.models.generate_content = AsyncMock(
        return_value=SimpleNamespace(
            text="Eligible women receive Rs 1500 [1].",
            usage_metadata=SimpleNamespace(
                prompt_token_count=120,
                candidates_token_count=15,
                total_token_count=135,
            ),
        )
    )
    llm = GeminiLLM(client=mock_client, model="gemini-3.5-flash-lite")
    res = await llm.generate_answer_with_usage("How much?", [_chunk("a.pdf", 1, 0.9)])

    assert res.text == "Eligible women receive Rs 1500 [1]."
    assert res.usage == TokenUsage(input_tokens=120, output_tokens=15, total_tokens=135)
    _, kwargs = mock_client.aio.models.generate_content.call_args
    assert kwargs["model"] == "gemini-3.5-flash-lite"


async def test_gemini_judge_uses_temperature_zero_and_strict_json() -> None:
    """GeminiJudge sends temperature=0.0, application/json, and only cited sources."""
    mock_client = MagicMock()
    mock_client.aio.models.generate_content = AsyncMock(
        return_value=SimpleNamespace(
            text=json.dumps(
                {
                    "claims": [{"claim": "Rs 1500 per month.", "supported": True, "reason": "ok"}],
                    "faithfulness": 1.0,
                    "faithfulness_reason": "Supported by [1].",
                    "answer_correctness": 1.0,
                    "correctness_reason": "Matches reference.",
                    "answer_relevancy": 5,
                    "relevancy_reason": "Direct answer.",
                }
            )
        )
    )
    judge = GeminiJudge(client=mock_client, model="gemini-2.5-pro")
    q = EvalQuestion(
        id="q1",
        question="What is the amount?",
        language="en",
        answerable=True,
        gold_file_names=["a.pdf"],
        gold_pages=[1],
        reference_answer="Rs 1500 per month.",
    )
    res = await judge.judge(
        q,
        "The amount is Rs 1500 per month [1].",
        [{"index": 1, "title": "Order", "page": 1, "text": "Rs 1500 per month."}],
    )
    assert res.model == "gemini-2.5-pro"
    assert res.faithfulness == pytest.approx(1.0)
    assert res.answer_correctness == pytest.approx(1.0)
    assert res.answer_relevancy == 5

    _, kwargs = mock_client.aio.models.generate_content.call_args
    assert kwargs["model"] == "gemini-2.5-pro"
    assert kwargs["config"].temperature == 0.0
    assert kwargs["config"].response_mime_type == "application/json"


async def test_evaluate_answers_end_to_end_and_save(tmp_path: Path) -> None:
    """evaluate_answers computes quality, citation validity, abstention, and saves JSONL + MD."""
    questions = [
        EvalQuestion(
            id="q1",
            question="English valid cited answer",
            language="en",
            answerable=True,
            gold_file_names=["a.pdf"],
            gold_pages=[1],
            reference_answer="Rs 1500 per month.",
        ),
        EvalQuestion(
            id="q2",
            question="Hindi invalid citation",
            language="hi",
            answerable=True,
            gold_file_names=["b.pdf"],
            gold_pages=[2],
            reference_answer="पात्र बालिकाओं को लाभ मिलता है।",
        ),
        EvalQuestion(
            id="q3",
            question="Hinglish false abstain",
            language="hinglish",
            answerable=True,
            gold_file_names=["c.pdf"],
            gold_pages=[1],
            reference_answer="Rs 6000 per year.",
        ),
        EvalQuestion(
            id="q4",
            question="Unanswerable abstains",
            language="en",
            answerable=False,
        ),
        EvalQuestion(
            id="q5",
            question="Unanswerable fails to abstain",
            language="en",
            answerable=False,
        ),
    ]

    ret_map = {
        "q1": RetrievalResult(
            chunks=[_chunk("a.pdf", 1, 0.85, "Rs 1500")],
            retrieval_ms=10.0,
            rerank_ms=0.0,
            reranker_active=False,
        ),
        "q2": RetrievalResult(
            chunks=[_chunk("b.pdf", 2, 0.80, "लाभ")],
            retrieval_ms=12.0,
            rerank_ms=0.0,
            reranker_active=False,
        ),
        "q3": RetrievalResult(
            chunks=[_chunk("c.pdf", 1, 0.20, "6000")],
            retrieval_ms=8.0,
            rerank_ms=0.0,
            reranker_active=False,
        ),
        "q4": RetrievalResult(
            chunks=[_chunk("a.pdf", 1, 0.15, "irrelevant")],
            retrieval_ms=7.0,
            rerank_ms=0.0,
            reranker_active=False,
        ),
        "q5": RetrievalResult(
            chunks=[_chunk("a.pdf", 1, 0.70, "irrelevant")],
            retrieval_ms=9.0,
            rerank_ms=0.0,
            reranker_active=False,
        ),
    }

    async def fake_retrieve(q: EvalQuestion, _k: int) -> RetrievalResult:
        return ret_map[q.id]

    gen_map = {
        "English valid cited answer": GeneratedAnswer(
            text="The amount is Rs 1500 per month [1].",
            usage=TokenUsage(input_tokens=100, output_tokens=10, total_tokens=110),
        ),
        "Hindi invalid citation": GeneratedAnswer(
            text="लाभ मिलता है [9].",
            usage=TokenUsage(input_tokens=90, output_tokens=8, total_tokens=98),
        ),
        "Unanswerable fails to abstain": GeneratedAnswer(
            text="It is 5% [1].",
            usage=TokenUsage(input_tokens=80, output_tokens=6, total_tokens=86),
        ),
    }

    async def fake_generate(q_text: str, _chunks: object) -> GeneratedAnswer:
        return gen_map[q_text]

    judge_responses = iter(
        [
            json.dumps(
                {
                    "claims": [{"claim": "Rs 1500/month", "supported": True, "reason": "ok"}],
                    "faithfulness": 1.0,
                    "faithfulness_reason": "All supported.",
                    "answer_correctness": 1.0,
                    "correctness_reason": "Exact match.",
                    "answer_relevancy": 5,
                    "relevancy_reason": "Complete.",
                }
            ),
            json.dumps(
                {
                    "claims": [{"claim": "लाभ मिलता है", "supported": False, "reason": "bad cite"}],
                    "faithfulness": 0.0,
                    "faithfulness_reason": "No valid cited source.",
                    "answer_correctness": 0.5,
                    "correctness_reason": "Partially right.",
                    "answer_relevancy": 4,
                    "relevancy_reason": "Relevant.",
                }
            ),
            json.dumps(
                {
                    "claims": [{"claim": "It is 5%", "supported": False, "reason": "not in [1]"}],
                    "faithfulness": 0.0,
                    "faithfulness_reason": "Unsupported.",
                    "answer_correctness": 0.0,
                    "correctness_reason": "Wrong.",
                    "answer_relevancy": 2,
                    "relevancy_reason": "Hallucinated.",
                }
            ),
        ]
    )

    mock_judge_client = MagicMock()
    mock_judge_client.aio.models.generate_content = AsyncMock(
        side_effect=lambda **_: SimpleNamespace(text=next(judge_responses))
    )
    judge = GeminiJudge(client=mock_judge_client, model="gemini-2.5-pro")

    records, summary = await evaluate_answers(
        questions=questions,
        retrieve_fn=fake_retrieve,
        generate_fn=fake_generate,
        judge=judge,
        top_k=5,
        min_score=0.35,
        label="cp2-test",
        dataset_path=Path("eval/questions.sample.jsonl"),
        generator_model="gemini-3.5-flash-lite",
    )

    assert len(records) == 5
    assert records[0].citation_valid is True
    assert records[1].citation_valid is False
    assert records[1].invalid_citations == [9]
    assert records[2].abstained is True
    assert records[3].abstained is True
    assert records[4].abstained is False
    assert records[4].judge["answer_correctness"] == 0.0

    overall = summary["overall"]
    assert overall["abstain_rate"] == pytest.approx(0.5)
    assert overall["false_abstain_rate"] == pytest.approx(1.0 / 3.0)
    assert overall["citation_validity_rate"] == pytest.approx(2.0 / 3.0)
    assert summary["tokens"]["total_tokens"] == 110 + 98 + 86

    jsonl_path, md_path = save_answer_results(
        records, summary, tmp_path, timestamp_str="20261126_160000"
    )
    assert jsonl_path.is_file()
    assert md_path.is_file()
    lines = jsonl_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 5
    first_row = json.loads(lines[0])
    assert first_row["judge"]["correctness_reason"] == "Exact match."
    md_text = md_path.read_text(encoding="utf-8")
    assert "# Answer Evaluation: cp2-test" in md_text
    assert "gemini-2.5-pro" in md_text
