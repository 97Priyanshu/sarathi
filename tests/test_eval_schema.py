"""Tests for eval.schema dataset loading and validation."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from eval.schema import EvalQuestion, format_report, load_questions, validate_dataset


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )


def test_load_questions_valid_five_sample(tmp_path: Path) -> None:
    """load_questions parses a valid 5-question dataset including optional history."""
    dataset = tmp_path / "questions.jsonl"
    rows = [
        {
            "id": "q1",
            "question": "How much is the assistance?",
            "language": "en",
            "answerable": True,
            "gold_file_names": ["doc1.pdf"],
            "gold_pages": [1],
            "reference_answer": "Rs 1500 per month.",
            "history": None,
            "notes": "",
        },
        {
            "id": "q2",
            "question": "पात्रता क्या है?",
            "language": "hi",
            "answerable": True,
            "gold_file_names": ["doc2.pdf"],
            "gold_pages": [2, 3],
            "reference_answer": "निर्धारित पात्रता।",
            "notes": "multi-page",
        },
        {
            "id": "q3",
            "question": "Kitne paise milte hain?",
            "language": "hinglish",
            "answerable": True,
            "gold_file_names": ["doc1.pdf"],
            "gold_pages": [2],
            "reference_answer": "Rs 6000 per year.",
            "history": [{"role": "user", "content": "PM Kisan?"}],
            "notes": "",
        },
        {
            "id": "q4",
            "question": "What is Mars weather?",
            "language": "en",
            "answerable": False,
            "gold_file_names": [],
            "gold_pages": [],
            "reference_answer": "",
            "notes": "unanswerable",
        },
        {
            "id": "q5",
            "question": "Metro ticket price kya hai?",
            "language": "hinglish",
            "answerable": False,
            "gold_file_names": [],
            "gold_pages": [],
            "reference_answer": "",
            "notes": "unanswerable",
        },
    ]
    _write_jsonl(dataset, rows)

    questions = load_questions(dataset)
    assert len(questions) == 5
    assert isinstance(questions[0], EvalQuestion)
    assert questions[2].history is not None
    assert questions[2].history[0].role == "user"


def test_load_questions_rejects_invalid_and_duplicates(tmp_path: Path) -> None:
    """load_questions rejects missing gold fields on answerable items and duplicate IDs."""
    bad_answerable = tmp_path / "bad.jsonl"
    _write_jsonl(
        bad_answerable,
        [
            {
                "id": "q1",
                "question": "Missing gold",
                "language": "en",
                "answerable": True,
                "gold_file_names": [],
                "gold_pages": [1],
                "reference_answer": "ans",
            }
        ],
    )
    with pytest.raises(ValueError, match="schema error"):
        load_questions(bad_answerable)

    dup_file = tmp_path / "dup.jsonl"
    row = {
        "id": "q1",
        "question": "Unanswerable",
        "language": "en",
        "answerable": False,
        "gold_file_names": [],
        "gold_pages": [],
        "reference_answer": "",
    }
    _write_jsonl(dup_file, [row, row])
    with pytest.raises(ValueError, match="duplicate question id"):
        load_questions(dup_file)


async def test_validate_dataset_counts_and_missing_db_files(tmp_path: Path) -> None:
    """validate_dataset reports language counts, answerable split, and missing DB files."""
    dataset = tmp_path / "questions.jsonl"
    _write_jsonl(
        dataset,
        [
            {
                "id": "q1",
                "question": "Q1",
                "language": "en",
                "answerable": True,
                "gold_file_names": ["found.pdf"],
                "gold_pages": [1],
                "reference_answer": "A1",
            },
            {
                "id": "q2",
                "question": "Q2",
                "language": "hi",
                "answerable": True,
                "gold_file_names": ["missing.pdf"],
                "gold_pages": [2],
                "reference_answer": "A2",
            },
            {
                "id": "q3",
                "question": "Q3",
                "language": "hinglish",
                "answerable": False,
                "gold_file_names": [],
                "gold_pages": [],
                "reference_answer": "",
            },
        ],
    )

    mock_session = AsyncMock()
    mock_session.execute.return_value = SimpleNamespace(all=lambda: [("found.pdf",)])

    report = await validate_dataset(dataset, session=mock_session, check_db=True)
    assert report.total == 3
    assert report.by_language == {"hi": 1, "en": 1, "hinglish": 1}
    assert report.answerable == 2
    assert report.unanswerable == 1
    assert report.missing_file_names == ["missing.pdf"]

    text = format_report(report)
    assert "hi=1, en=1, hinglish=1" in text
    assert "Answerable: 2 | Unanswerable: 1" in text
    assert "missing.pdf" in text
