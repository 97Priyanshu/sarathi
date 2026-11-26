"""Tests for scripts.sweep_threshold."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.sweep_threshold import (
    ScoredQuestion,
    compute_threshold_metrics,
    format_sweep_table,
    generate_thresholds,
    load_scored_from_file,
    pick_best_threshold,
    sweep_thresholds,
)


def test_compute_threshold_metrics_precision_recall_and_false_abstain() -> None:
    """compute_threshold_metrics computes TP/FP/FN/TN, precision, recall, F1, false-abstain."""
    items = [
        ScoredQuestion(id="a1", answerable=True, top_score=0.80),
        ScoredQuestion(id="a2", answerable=True, top_score=0.40),
        ScoredQuestion(id="u1", answerable=False, top_score=0.20),
        ScoredQuestion(id="u2", answerable=False, top_score=0.50),
    ]
    m = compute_threshold_metrics(items, threshold=0.45)
    # At 0.45: u1 (0.20) TP, u2 (0.50) FN, a2 (0.40) FP, a1 (0.80) TN
    assert (m.tp, m.fp, m.fn, m.tn) == (1, 1, 1, 1)
    assert m.precision == pytest.approx(0.5)
    assert m.recall == pytest.approx(0.5)
    assert m.f1 == pytest.approx(0.5)
    assert m.false_abstain_rate == pytest.approx(0.5)


def test_sweep_and_pick_best_threshold() -> None:
    """sweep_thresholds + pick_best_threshold finds the separating threshold."""
    items = [
        ScoredQuestion(id="a1", answerable=True, top_score=0.75),
        ScoredQuestion(id="a2", answerable=True, top_score=0.55),
        ScoredQuestion(id="u1", answerable=False, top_score=0.25),
        ScoredQuestion(id="u2", answerable=False, top_score=None),
    ]
    thresholds = generate_thresholds(0.2, 0.7, 0.1)
    results = sweep_thresholds(items, thresholds)
    best = pick_best_threshold(results)
    assert best is not None
    assert best.threshold == pytest.approx(0.3)
    assert best.precision == pytest.approx(1.0)
    assert best.recall == pytest.approx(1.0)
    assert best.f1 == pytest.approx(1.0)

    table = format_sweep_table(results)
    assert "Best F1 threshold: 0.30" in table


def test_load_scored_from_jsonl_and_json(tmp_path: Path) -> None:
    """load_scored_from_file reads both .jsonl and .json formats."""
    jsonl_file = tmp_path / "res.jsonl"
    jsonl_file.write_text(
        json.dumps({"id": "q1", "answerable": True, "top_score": 0.6}) + "\n"
        + json.dumps({"id": "q2", "answerable": False, "top_score": 0.2}) + "\n",
        encoding="utf-8",
    )
    loaded_jsonl = load_scored_from_file(jsonl_file)
    assert len(loaded_jsonl) == 2
    assert loaded_jsonl[0].top_score == pytest.approx(0.6)

    json_file = tmp_path / "res.json"
    json_file.write_text(
        json.dumps({"questions": [{"id": "q3", "answerable": False, "top_score": None}]}),
        encoding="utf-8",
    )
    loaded_json = load_scored_from_file(json_file)
    assert len(loaded_json) == 1
    assert loaded_json[0].top_score is None
