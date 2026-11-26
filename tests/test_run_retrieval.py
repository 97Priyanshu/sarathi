"""Tests for eval.run_retrieval metrics, latency stats, and report generation."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.retrieval.fusion import reciprocal_rank_fusion_many
from app.retrieval.rewrite import QueryRewriter
from app.retrieval.vector import RetrievedChunk
from eval.run_retrieval import (
    build_parser,
    evaluate_retrieval,
    percentile,
    render_markdown_report,
    save_report,
    score_question,
)
from eval.schema import EvalQuestion, HistoryTurn


def _chunk(file_name: str, page: int, score: float) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        text="sample text",
        title="Sample Doc",
        page=page,
        source_url=None,
        score=score,
        file_name=file_name,
    )


def test_percentile_computes_p50_and_p95() -> None:
    """percentile returns expected interpolated values."""
    vals = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert percentile(vals, 50) == pytest.approx(30.0)
    assert percentile(vals, 95) == pytest.approx(48.0)
    assert percentile([], 50) == 0.0


def test_score_question_retrieval_metrics_and_abstention() -> None:
    """score_question computes hit@k, MRR, recall@5, and false-abstain."""
    q = EvalQuestion(
        id="q1",
        question="Test?",
        language="en",
        answerable=True,
        gold_file_names=["doc.pdf"],
        gold_pages=[2, 4],
        reference_answer="ans",
    )
    chunks = [
        _chunk("other.pdf", 1, 0.8),
        _chunk("doc.pdf", 2, 0.7),
        _chunk("doc.pdf", 2, 0.65),
        _chunk("doc.pdf", 4, 0.6),
    ]
    res = score_question(q, chunks=chunks, min_score=0.35, embed_ms=12.0, search_ms=3.0)
    assert res.hit_at_1 == 0.0
    assert res.hit_at_3 == 1.0
    assert res.hit_at_5 == 1.0
    assert res.mrr == pytest.approx(0.5)
    assert res.recall_at_5 == pytest.approx(1.0)
    assert res.abstained is False


async def test_evaluate_retrieval_fake_five_questions_and_save(tmp_path: Path) -> None:
    """evaluate_retrieval runs on a 5-question fake dataset and saves JSON + MD reports."""
    questions = [
        EvalQuestion(
            id="q1",
            question="English hit@1",
            language="en",
            answerable=True,
            gold_file_names=["a.pdf"],
            gold_pages=[1],
            reference_answer="A1",
        ),
        EvalQuestion(
            id="q2",
            question="Hindi hit@3 false abstain",
            language="hi",
            answerable=True,
            gold_file_names=["b.pdf"],
            gold_pages=[3],
            reference_answer="A2",
        ),
        EvalQuestion(
            id="q3",
            question="Hinglish miss",
            language="hinglish",
            answerable=True,
            gold_file_names=["c.pdf"],
            gold_pages=[5],
            reference_answer="A3",
        ),
        EvalQuestion(
            id="q4",
            question="English unanswerable abstains",
            language="en",
            answerable=False,
            gold_file_names=[],
            gold_pages=[],
            reference_answer="",
        ),
        EvalQuestion(
            id="q5",
            question="Hinglish unanswerable fails to abstain",
            language="hinglish",
            answerable=False,
            gold_file_names=[],
            gold_pages=[],
            reference_answer="",
        ),
    ]

    fake_results = {
        "English hit@1": [_chunk("a.pdf", 1, 0.9)],
        "Hindi hit@3 false abstain": [_chunk("x.pdf", 1, 0.3), _chunk("b.pdf", 3, 0.25)],
        "Hinglish miss": [_chunk("z.pdf", 9, 0.7)],
        "English unanswerable abstains": [_chunk("a.pdf", 1, 0.2)],
        "Hinglish unanswerable fails to abstain": [_chunk("a.pdf", 1, 0.6)],
    }

    def _sig(text: str) -> float:
        return float(sum(ord(c) * (i + 1) for i, c in enumerate(text)))

    async def fake_embed(text: str) -> list[float]:
        return [_sig(text)]

    by_sig = {_sig(k): v for k, v in fake_results.items()}

    async def fake_search(vec: list[float], top_k: int) -> list[RetrievedChunk]:
        return by_sig[vec[0]][:top_k]

    report = await evaluate_retrieval(
        questions=questions,
        embed_fn=fake_embed,
        search_fn=fake_search,
        top_k=5,
        min_score=0.35,
        label="baseline",
        dataset_path=Path("eval/questions.sample.jsonl"),
        config_override={
            "embedding_model": "fake-embed",
            "embedding_dim": 1,
            "top_k": 5,
            "min_score": 0.35,
            "dataset_path": "eval/questions.sample.jsonl",
        },
    )

    overall = report["overall"]
    assert overall["total"] == 5
    assert overall["answerable_count"] == 3
    assert overall["unanswerable_count"] == 2
    assert overall["hit_at_1"] == pytest.approx(1 / 3)
    assert overall["hit_at_3"] == pytest.approx(2 / 3)
    assert overall["abstain_rate"] == pytest.approx(0.5)
    assert overall["false_abstain_rate"] == pytest.approx(1 / 3)

    assert set(report["by_language"].keys()) == {"hi", "en", "hinglish"}
    assert "p50_ms" in report["latency_ms"]["embed"]
    assert "p95_ms" in report["latency_ms"]["search"]
    assert "p50_ms" in report["latency_ms"]["rerank"]

    json_path, md_path = save_report(report, tmp_path, timestamp_str="20261126_143000")
    assert json_path.name == "20261126_143000_baseline.json"
    assert md_path.name == "20261126_143000_baseline.md"

    saved_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved_json["label"] == "baseline"
    md_text = render_markdown_report(report)
    assert "## Per-Stage Latency (ms)" in md_text
    assert "| rerank |" in md_text
    assert "| overall |" in md_text


def test_build_parser_supports_mode_and_reranker_flags() -> None:
    """CLI parser accepts --mode, --reranker, and --rewrite with optional --label."""
    parser = build_parser()
    for mode in ("vector", "keyword", "hybrid"):
        for reranker in ("none", "cohere", "llm"):
            for rewrite in ("off", "auto", "always"):
                args = parser.parse_args(
                    ["--mode", mode, "--reranker", reranker, "--rewrite", rewrite]
                )
                assert args.mode == mode
                assert args.reranker == reranker
                assert args.rewrite == rewrite
                assert args.label is None


async def test_evaluate_retrieval_supports_history_and_rewrite() -> None:
    """evaluate_retrieval passes EvalQuestion.history to rewriter and merges variants via RRF."""
    followup_q = EvalQuestion(
        id="q_followup",
        question="isme kitna paisa milta hai?",
        language="hinglish",
        answerable=True,
        gold_file_names=["ladli_behna.pdf"],
        gold_pages=[1],
        reference_answer="1250 per month",
        history=[
            HistoryTurn(role="user", content="Ladli Behna Yojana kya hai?"),
            HistoryTurn(role="assistant", content="MP ki mahila kalyan yojana hai."),
        ],
    )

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
    rewriter = QueryRewriter(client=mock_client)

    gold_chunk = _chunk("ladli_behna.pdf", 1, 0.9)
    other_chunk = _chunk("other.pdf", 2, 0.4)

    async def fake_retrieve_question(
        q: EvalQuestion, k: int
    ) -> tuple[list[RetrievedChunk], float, float, float, float]:
        rw = await rewriter.rewrite(q.question, history=q.history, mode="auto")
        lists = [
            [gold_chunk, other_chunk] if ("Ladli" in query or "लाड़ली" in query) else [other_chunk]
            for query in rw.all_queries()
        ]
        merged = reciprocal_rank_fusion_many(lists, k=60, top_k=k)
        return merged, 5.0, 2.0, 0.0, 10.0

    report = await evaluate_retrieval(
        questions=[followup_q],
        embed_fn=None,
        search_fn=None,
        top_k=5,
        min_score=0.0,
        label="rewrite_test",
        dataset_path=Path("eval/questions.jsonl"),
        retrieve_question_fn=fake_retrieve_question,
        rewrite_mode="auto",
    )

    assert report["config"]["rewrite"] == "auto"
    assert report["overall"]["hit_at_1"] == 1.0
    assert report["latency_ms"]["rewrite"]["p50_ms"] == pytest.approx(10.0)
    mock_generate.assert_awaited_once()
