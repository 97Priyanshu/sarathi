"""Run a configurable matrix of retrieval + answer experiments and write summary.md."""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.db.session import async_session_factory, engine
from app.retrieval.rerank import RerankerMode
from app.retrieval.rewrite import RewriteMode
from app.retrieval.search import RetrievalMode
from eval.run_answers import (
    _run_with_db as run_answers_with_db,
)
from eval.run_answers import (
    resolve_dataset_path,
    resolve_judge_model,
    save_answer_results,
)
from eval.run_retrieval import (
    DEFAULT_RESULTS_DIR,
    _fmt_metric,
    get_git_commit,
    save_report,
)
from eval.run_retrieval import (
    _run_with_db as run_retrieval_with_db,
)
from eval.schema import EvalQuestion, load_questions

DEFAULT_SUMMARY_PATH = DEFAULT_RESULTS_DIR / "summary.md"
DEFAULT_MODES: tuple[RetrievalMode, ...] = ("vector", "hybrid")
DEFAULT_RERANKERS: tuple[RerankerMode, ...] = ("none", "llm")
DEFAULT_REWRITES: tuple[RewriteMode, ...] = ("off", "auto")
DEFAULT_CHUNK_SETS: tuple[str, ...] = ("default",)


@dataclass(frozen=True)
class ExperimentConfig:
    """Single experiment configuration in the evaluation matrix."""

    mode: RetrievalMode
    reranker: RerankerMode
    rewrite: RewriteMode
    chunk_set: str

    @property
    def label(self) -> str:
        return f"{self.mode}_{self.reranker}_{self.rewrite}_{self.chunk_set}"


@dataclass(frozen=True)
class ExperimentRow:
    """Aggregated metrics for one experiment configuration."""

    mode: str
    reranker: str
    rewrite: str
    chunk_set: str
    hit_at_5: float | None
    mrr: float | None
    faithfulness: float | None
    correctness: float | None
    correct_abstain: float | None
    false_abstain: float | None
    p50_ms: float
    p95_ms: float
    cost_per_question_usd: float


def build_matrix(
    modes: Sequence[RetrievalMode],
    rerankers: Sequence[RerankerMode],
    rewrites: Sequence[RewriteMode],
    chunk_sets: Sequence[str],
) -> list[ExperimentConfig]:
    """Build the Cartesian product of experiment dimensions."""
    return [
        ExperimentConfig(
            mode=mode,
            reranker=reranker,
            rewrite=rewrite,
            chunk_set=chunk_set,
        )
        for mode, reranker, rewrite, chunk_set in itertools.product(
            modes, rerankers, rewrites, chunk_sets
        )
    ]


def extract_experiment_row(
    cfg: ExperimentConfig,
    retrieval_report: dict[str, Any],
    answer_summary: dict[str, Any],
) -> ExperimentRow:
    """Combine retrieval and answer evaluation reports into a single summary row."""
    ret_overall = retrieval_report["overall"]
    ans_overall = answer_summary["overall"]
    lat = answer_summary["latency_ms"]
    pipeline_lat = lat.get("pipeline") or lat["total"]
    cost_per_q = float(answer_summary.get("cost", {}).get("per_question_usd", 0.0))

    return ExperimentRow(
        mode=cfg.mode,
        reranker=cfg.reranker,
        rewrite=cfg.rewrite,
        chunk_set=cfg.chunk_set,
        hit_at_5=ret_overall.get("hit_at_5"),
        mrr=ret_overall.get("mrr"),
        faithfulness=ans_overall.get("faithfulness"),
        correctness=ans_overall.get("answer_correctness"),
        correct_abstain=ans_overall.get("abstain_rate"),
        false_abstain=ans_overall.get("false_abstain_rate"),
        p50_ms=float(pipeline_lat["p50_ms"]),
        p95_ms=float(pipeline_lat["p95_ms"]),
        cost_per_question_usd=cost_per_q,
    )


def render_summary_markdown(
    rows: Sequence[ExperimentRow],
    *,
    dataset_path: Path,
    question_count: int,
    generator_model: str,
    judge_model: str,
    temperature: float,
    timestamp: str | None = None,
    git_commit: str | None = None,
) -> str:
    """Render the experiment matrix results as a single Markdown summary table."""
    ts = timestamp or datetime.now().isoformat(timespec="seconds")
    commit = git_commit or get_git_commit()
    lines = [
        "# Sarathi Experiment Matrix Summary",
        "",
        f"- **Timestamp:** {ts}",
        f"- **Git commit:** `{commit}`",
        f"- **Dataset:** `{str(dataset_path).replace('\\', '/')}` ({question_count} questions)",
        f"- **Models:** generator=`{generator_model}`, judge=`{judge_model}`",
        f"- **Temperature:** {temperature}",
        "",
        (
            "| Mode | Reranker | Rewrite | Chunk Set | Hit@5 | MRR | "
            "Faithfulness | Correctness | Correct-Abstain | False-Abstain | "
            "p50 (ms) | p95 (ms) | Cost / Q (USD) |"
        ),
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {r.mode} | {r.reranker} | {r.rewrite} | {r.chunk_set} | "
            f"{_fmt_metric(r.hit_at_5)} | {_fmt_metric(r.mrr)} | "
            f"{_fmt_metric(r.faithfulness)} | {_fmt_metric(r.correctness)} | "
            f"{_fmt_metric(r.correct_abstain)} | {_fmt_metric(r.false_abstain)} | "
            f"{r.p50_ms:.1f} | {r.p95_ms:.1f} | ${r.cost_per_question_usd:.6f} |"
        )
    lines.append("")
    return "\n".join(lines)


async def run_matrix(
    matrix: Sequence[ExperimentConfig],
    *,
    run_one_fn: Callable[[ExperimentConfig], Awaitable[ExperimentRow]],
) -> list[ExperimentRow]:
    """Execute each experiment config sequentially and collect summary rows."""
    rows: list[ExperimentRow] = []
    for cfg in matrix:
        rows.append(await run_one_fn(cfg))
    return rows


def load_matrix_from_json(config_path: Path) -> list[ExperimentConfig]:
    """Load matrix dimensions or explicit runs from a JSON file."""
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return [
            ExperimentConfig(
                mode=item["mode"],
                reranker=item["reranker"],
                rewrite=item["rewrite"],
                chunk_set=item.get("chunk_set", "default"),
            )
            for item in raw
        ]
    return build_matrix(
        modes=raw.get("modes", list(DEFAULT_MODES)),
        rerankers=raw.get("rerankers", list(DEFAULT_RERANKERS)),
        rewrites=raw.get("rewrites", list(DEFAULT_REWRITES)),
        chunk_sets=raw.get("chunk_sets", list(DEFAULT_CHUNK_SETS)),
    )


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for the experiment matrix runner."""
    parser = argparse.ArgumentParser(
        prog="python -m scripts.run_experiments",
        description="Run retrieval + answer evaluation matrix and write eval/results/summary.md.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional JSON file defining matrix dimensions or explicit experiment list.",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["vector", "keyword", "hybrid"],
        default=list(DEFAULT_MODES),
        help="Retrieval modes to evaluate (default: vector hybrid).",
    )
    parser.add_argument(
        "--rerankers",
        nargs="+",
        choices=["none", "cohere", "llm"],
        default=list(DEFAULT_RERANKERS),
        help="Rerankers to evaluate (default: none llm).",
    )
    parser.add_argument(
        "--rewrites",
        nargs="+",
        choices=["off", "auto", "always"],
        default=list(DEFAULT_REWRITES),
        help="Query rewrite modes to evaluate (default: off auto).",
    )
    parser.add_argument(
        "--chunk-sets",
        nargs="+",
        default=list(DEFAULT_CHUNK_SETS),
        help="Chunk sets to evaluate (default: default).",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Path to evaluation JSONL dataset (defaults to eval/questions.jsonl or sample).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory for saving per-run reports (default: eval/results).",
    )
    parser.add_argument(
        "--summary-path",
        type=Path,
        default=DEFAULT_SUMMARY_PATH,
        help="Path for writing the summary Markdown table (default: eval/results/summary.md).",
    )
    parser.add_argument("--top-k", type=int, default=None, help="Override TOP_K / RERANK_TOP_K.")
    parser.add_argument(
        "--min-score",
        type=float,
        default=None,
        help="Override MIN_VECTOR_SCORE / MIN_RERANK_SCORE.",
    )
    parser.add_argument(
        "--rerank-candidates",
        type=int,
        default=None,
        help="Override RERANK_CANDIDATES from settings.",
    )
    parser.add_argument(
        "--judge-model",
        default=None,
        help="Override JUDGE_MODEL (falls back to JUDGE_MODEL env or LLM_MODEL).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Generator temperature for deterministic experiments (default: 0.0).",
    )
    return parser


async def _async_main(args: argparse.Namespace) -> int:
    settings = get_settings()
    dataset_path = resolve_dataset_path(args.dataset)
    questions: Sequence[EvalQuestion] = load_questions(dataset_path)
    if not questions:
        print(f"No questions found in {dataset_path}")
        return 1

    matrix = (
        load_matrix_from_json(args.config)
        if args.config is not None
        else build_matrix(
            modes=args.modes,
            rerankers=args.rerankers,
            rewrites=args.rewrites,
            chunk_sets=args.chunk_sets,
        )
    )
    if not matrix:
        print("Empty experiment matrix.")
        return 1

    judge_model = resolve_judge_model(settings.LLM_MODEL, args.judge_model)
    ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")

    async def _run_one(cfg: ExperimentConfig) -> ExperimentRow:
        reranker_active = cfg.reranker != "none"
        top_k = (
            args.top_k
            if args.top_k is not None
            else (settings.RERANK_TOP_K if reranker_active else settings.TOP_K)
        )
        min_score = (
            args.min_score
            if args.min_score is not None
            else (settings.MIN_RERANK_SCORE if reranker_active else settings.MIN_VECTOR_SCORE)
        )
        print(f"Running experiment: {cfg.label} (top_k={top_k}, min_score={min_score})")
        async with async_session_factory() as session:
            ret_report = await run_retrieval_with_db(
                questions=questions,
                session=session,
                top_k=top_k,
                min_score=min_score,
                label=f"{cfg.label}_retrieval",
                dataset_path=dataset_path,
                mode=cfg.mode,
                reranker_mode=cfg.reranker,
                rerank_candidates=args.rerank_candidates,
                rewrite_mode=cfg.rewrite,
                chunk_set=cfg.chunk_set,
            )
            save_report(ret_report, args.results_dir, timestamp_str=ts_str)

            records, ans_summary = await run_answers_with_db(
                questions=questions,
                session=session,
                top_k=top_k,
                min_score=min_score,
                label=f"{cfg.label}_answers",
                dataset_path=dataset_path,
                mode=cfg.mode,
                reranker_mode=cfg.reranker,
                rerank_candidates=args.rerank_candidates,
                rewrite_mode=cfg.rewrite,
                judge_model=judge_model,
                chunk_set=cfg.chunk_set,
                temperature=args.temperature,
            )
            save_answer_results(records, ans_summary, args.results_dir, timestamp_str=ts_str)

        return extract_experiment_row(cfg, ret_report, ans_summary)

    try:
        rows = await run_matrix(matrix, run_one_fn=_run_one)
    finally:
        await engine.dispose()

    summary_md = render_summary_markdown(
        rows,
        dataset_path=dataset_path,
        question_count=len(questions),
        generator_model=settings.LLM_MODEL,
        judge_model=judge_model,
        temperature=args.temperature,
    )
    args.summary_path.parent.mkdir(parents=True, exist_ok=True)
    args.summary_path.write_text(summary_md, encoding="utf-8")

    summary_json_path = args.summary_path.with_suffix(".json")
    summary_json_path.write_text(
        json.dumps([asdict(r) for r in rows], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(summary_md)
    print(f"Saved experiment summary: {args.summary_path}")
    return 0


def main() -> None:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_async_main(args)))


if __name__ == "__main__":
    main()
