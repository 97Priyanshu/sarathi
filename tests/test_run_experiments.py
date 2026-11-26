"""Tests for scripts/run_experiments.py matrix runner and summary generation."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.run_experiments import (
    ExperimentConfig,
    build_matrix,
    build_parser,
    extract_experiment_row,
    load_matrix_from_json,
    render_summary_markdown,
    run_matrix,
)


def test_build_matrix_cartesian_product() -> None:
    matrix = build_matrix(
        modes=["vector", "hybrid"],
        rerankers=["none", "llm"],
        rewrites=["off", "auto"],
        chunk_sets=["default", "small_600"],
    )
    assert len(matrix) == 16
    assert matrix[0] == ExperimentConfig(
        mode="vector", reranker="none", rewrite="off", chunk_set="default"
    )
    assert matrix[-1] == ExperimentConfig(
        mode="hybrid", reranker="llm", rewrite="auto", chunk_set="small_600"
    )


def test_load_matrix_from_json_dimensions_and_list(tmp_path: Path) -> None:
    dims_path = tmp_path / "dims.json"
    dims_path.write_text(
        json.dumps(
            {
                "modes": ["hybrid"],
                "rerankers": ["none", "llm"],
                "rewrites": ["auto"],
                "chunk_sets": ["default"],
            }
        ),
        encoding="utf-8",
    )
    assert len(load_matrix_from_json(dims_path)) == 2

    explicit_path = tmp_path / "list.json"
    explicit_path.write_text(
        json.dumps(
            [
                {"mode": "vector", "reranker": "none", "rewrite": "off"},
                {"mode": "hybrid", "reranker": "llm", "rewrite": "auto", "chunk_set": "c600"},
            ]
        ),
        encoding="utf-8",
    )
    loaded = load_matrix_from_json(explicit_path)
    assert len(loaded) == 2
    assert loaded[0].chunk_set == "default"
    assert loaded[1].chunk_set == "c600"


def test_extract_and_render_summary_markdown() -> None:
    cfg = ExperimentConfig(mode="hybrid", reranker="llm", rewrite="auto", chunk_set="default")
    ret_report = {"overall": {"hit_at_5": 0.85, "mrr": 0.72}}
    ans_summary = {
        "overall": {
            "faithfulness": 0.91,
            "answer_correctness": 0.80,
            "abstain_rate": 0.90,
            "false_abstain_rate": 0.05,
        },
        "latency_ms": {
            "pipeline": {"p50_ms": 1420.5, "p95_ms": 2890.0},
            "total": {"p50_ms": 3000.0, "p95_ms": 5000.0},
        },
        "cost": {"per_question_usd": 0.00042},
    }

    row = extract_experiment_row(cfg, ret_report, ans_summary)
    md = render_summary_markdown(
        [row],
        dataset_path=Path("eval/questions.jsonl"),
        question_count=30,
        generator_model="gemini-3.5-flash-lite",
        judge_model="gemini-3.5-flash-lite",
        temperature=0.0,
        timestamp="2026-11-26T16:30:00",
        git_commit="abc1234",
    )
    assert "| Mode | Reranker | Rewrite | Chunk Set | Hit@5 | MRR |" in md
    assert "| hybrid | llm | auto | default | 0.850 | 0.720 |" in md
    assert "0.910 | 0.800 | 0.900 | 0.050 | 1420.5 | 2890.0 | $0.000420 |" in md
    assert "**Temperature:** 0.0" in md


async def test_run_matrix_executes_all_configs() -> None:
    matrix = build_matrix(["vector"], ["none"], ["off", "auto"], ["default"])

    async def fake_run(cfg: ExperimentConfig) -> object:
        return extract_experiment_row(
            cfg,
            {"overall": {"hit_at_5": 0.5, "mrr": 0.4}},
            {
                "overall": {
                    "faithfulness": 0.8,
                    "answer_correctness": 0.7,
                    "abstain_rate": 1.0,
                    "false_abstain_rate": 0.0,
                },
                "latency_ms": {"pipeline": {"p50_ms": 100.0, "p95_ms": 200.0}},
                "cost": {"per_question_usd": 0.0001},
            },
        )

    rows = await run_matrix(matrix, run_one_fn=fake_run)  # type: ignore[arg-type]
    assert [r.rewrite for r in rows] == ["off", "auto"]  # type: ignore[attr-defined]


def test_cli_parser_defaults_to_temperature_zero() -> None:
    parser = build_parser()
    args = parser.parse_args([])
    assert args.temperature == 0.0
    assert args.summary_path == Path("eval/results/summary.md")
