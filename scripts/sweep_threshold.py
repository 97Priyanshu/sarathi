"""Sweep abstain threshold and print precision/recall on the unanswerable set."""

from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from app.core.config import get_settings
from app.db.session import async_session_factory, engine
from app.ingest.embed import GeminiEmbedder
from app.retrieval.rerank import RerankerMode, get_reranker
from app.retrieval.rewrite import HistoryTurn as RewriteHistoryTurn
from app.retrieval.rewrite import QueryRewriter, RewriteMode
from app.retrieval.search import (
    QUERY_TASK_TYPE,
    RetrievalMode,
    retrieve_and_rerank,
)
from eval.run_answers import resolve_dataset_path
from eval.schema import load_questions


@dataclass(frozen=True)
class ScoredQuestion:
    """Minimal question record needed for threshold sweeping."""

    id: str
    answerable: bool
    top_score: float | None


@dataclass(frozen=True)
class ThresholdMetrics:
    """Precision/recall and confusion counts for one abstain threshold."""

    threshold: float
    tp: int
    fp: int
    fn: int
    tn: int
    precision: float | None
    recall: float | None
    f1: float | None
    false_abstain_rate: float | None


def compute_threshold_metrics(
    items: Sequence[ScoredQuestion],
    threshold: float,
) -> ThresholdMetrics:
    """Evaluate abstention precision/recall on unanswerable questions at `threshold`."""
    tp = fp = fn = tn = 0
    for item in items:
        abstained = item.top_score is None or item.top_score < threshold
        if not item.answerable:
            if abstained:
                tp += 1
            else:
                fn += 1
        else:
            if abstained:
                fp += 1
            else:
                tn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    recall = tp / (tp + fn) if (tp + fn) > 0 else None
    f1 = (
        (2.0 * precision * recall / (precision + recall))
        if (precision is not None and recall is not None and (precision + recall) > 0)
        else None
    )
    false_abstain_rate = fp / (fp + tn) if (fp + tn) > 0 else None

    return ThresholdMetrics(
        threshold=round(threshold, 6),
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=precision,
        recall=recall,
        f1=f1,
        false_abstain_rate=false_abstain_rate,
    )


def generate_thresholds(min_val: float, max_val: float, step: float) -> list[float]:
    """Generate inclusive threshold grid from min_val to max_val."""
    if step <= 0:
        raise ValueError("step must be positive")
    if max_val < min_val:
        raise ValueError("max_val must be >= min_val")
    values: list[float] = []
    idx = 0
    while True:
        val = round(min_val + idx * step, 6)
        if val > max_val + 1e-9:
            break
        values.append(min(val, max_val))
        idx += 1
    return values


def sweep_thresholds(
    items: Sequence[ScoredQuestion],
    thresholds: Sequence[float],
) -> list[ThresholdMetrics]:
    """Compute ThresholdMetrics across all candidate thresholds."""
    return [compute_threshold_metrics(items, t) for t in thresholds]


def pick_best_threshold(results: Sequence[ThresholdMetrics]) -> ThresholdMetrics | None:
    """Pick the threshold maximizing F1 on unanswerable abstention (tie-break: lowest FP)."""
    valid = [r for r in results if r.f1 is not None]
    if not valid:
        return None
    return max(
        valid,
        key=lambda r: (
            r.f1 or 0.0,
            -(r.false_abstain_rate or 0.0),
            -r.threshold,
        ),
    )


def load_scored_from_file(path: Path) -> list[ScoredQuestion]:
    """Load ScoredQuestion items from an eval/results/*.jsonl or *.json file."""
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")

    if path.suffix.lower() == ".jsonl":
        items: list[ScoredQuestion] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                items.append(
                    ScoredQuestion(
                        id=str(row["id"]),
                        answerable=bool(row["answerable"]),
                        top_score=row.get("top_score"),
                    )
                )
        return items

    data = json.loads(path.read_text(encoding="utf-8"))
    raw_questions = data.get("questions", []) if isinstance(data, dict) else data
    return [
        ScoredQuestion(
            id=str(row["id"]),
            answerable=bool(row["answerable"]),
            top_score=row.get("top_score"),
        )
        for row in raw_questions
    ]


def _fmt(val: float | None) -> str:
    return "-" if val is None else f"{val:.3f}"


def format_sweep_table(results: Sequence[ThresholdMetrics]) -> str:
    """Format threshold sweep results as a readable table."""
    lines = [
        "| Threshold | Precision | Recall | F1 | False-Abstain | TP/FP/FN/TN |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        counts = f"{r.tp}/{r.fp}/{r.fn}/{r.tn}"
        lines.append(
            f"| {r.threshold:.2f} | {_fmt(r.precision)} | {_fmt(r.recall)} | "
            f"{_fmt(r.f1)} | {_fmt(r.false_abstain_rate)} | {counts} |"
        )
    best = pick_best_threshold(results)
    if best is not None:
        lines.append("")
        lines.append(
            f"Best F1 threshold: {best.threshold:.2f} "
            f"(precision={_fmt(best.precision)}, recall={_fmt(best.recall)}, "
            f"f1={_fmt(best.f1)}, false_abstain={_fmt(best.false_abstain_rate)})"
        )
    return "\n".join(lines)


async def _collect_scores_from_db(
    dataset_path: Path,
    *,
    mode: RetrievalMode,
    reranker_mode: RerankerMode,
    rewrite_mode: RewriteMode,
    top_k: int,
    rerank_candidates: int | None,
) -> list[ScoredQuestion]:
    questions = load_questions(dataset_path)
    embedder = GeminiEmbedder(task_type=QUERY_TASK_TYPE) if mode in ("vector", "hybrid") else None
    reranker = get_reranker(reranker_mode)
    rewriter = QueryRewriter()

    scored: list[ScoredQuestion] = []
    try:
        async with async_session_factory() as session:
            for q in questions:
                history = (
                    [RewriteHistoryTurn(role=t.role, content=t.content) for t in q.history]
                    if q.history
                    else None
                )
                ret = await retrieve_and_rerank(
                    session,
                    q.question,
                    top_k=top_k,
                    mode=mode,
                    embedder=embedder,
                    reranker=reranker,
                    reranker_mode=reranker_mode,
                    rerank_candidates=rerank_candidates,
                    history=history,
                    rewrite_mode=rewrite_mode,
                    rewriter=rewriter,
                )
                top_score = (
                    ret.max_raw_score
                    if (ret.max_raw_score is not None and not ret.reranker_active)
                    else max((c.score for c in ret.chunks), default=None)
                )
                scored.append(
                    ScoredQuestion(
                        id=q.id,
                        answerable=q.answerable,
                        top_score=top_score,
                    )
                )
    finally:
        await engine.dispose()
    return scored


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for threshold sweep."""
    parser = argparse.ArgumentParser(
        prog="python -m scripts.sweep_threshold",
        description="Sweep abstain threshold and print precision/recall on unanswerable set.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional eval/results/*.jsonl or *.json file to sweep offline without DB/API.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Dataset path for live retrieval (defaults to eval/questions.jsonl or sample).",
    )
    parser.add_argument("--min", dest="min_val", type=float, default=0.0, help="Min threshold.")
    parser.add_argument("--max", dest="max_val", type=float, default=1.0, help="Max threshold.")
    parser.add_argument("--step", type=float, default=0.05, help="Threshold step size.")
    parser.add_argument(
        "--mode",
        choices=["vector", "keyword", "hybrid"],
        default=None,
        help="Retrieval mode (default: RETRIEVAL_MODE from settings).",
    )
    parser.add_argument(
        "--reranker",
        choices=["none", "cohere", "llm"],
        default=None,
        help="Reranker backend (default: RERANKER from settings).",
    )
    parser.add_argument(
        "--rewrite",
        choices=["off", "auto", "always"],
        default=None,
        help="Rewrite mode (default: REWRITE from settings).",
    )
    parser.add_argument("--top-k", type=int, default=None, help="Override TOP_K / RERANK_TOP_K.")
    parser.add_argument(
        "--rerank-candidates",
        type=int,
        default=None,
        help="Override RERANK_CANDIDATES.",
    )
    return parser


async def _async_main(args: argparse.Namespace) -> int:
    thresholds = generate_thresholds(args.min_val, args.max_val, args.step)

    if args.input is not None:
        items = load_scored_from_file(args.input)
    else:
        settings = get_settings()
        mode: RetrievalMode = args.mode if args.mode is not None else settings.RETRIEVAL_MODE
        reranker_mode: RerankerMode = (
            args.reranker if args.reranker is not None else settings.RERANKER
        )
        rewrite_mode: RewriteMode = args.rewrite if args.rewrite is not None else settings.REWRITE
        reranker_active = reranker_mode != "none"
        top_k = (
            args.top_k
            if args.top_k is not None
            else (settings.RERANK_TOP_K if reranker_active else settings.TOP_K)
        )
        dataset_path = resolve_dataset_path(args.dataset)
        items = await _collect_scores_from_db(
            dataset_path,
            mode=mode,
            reranker_mode=reranker_mode,
            rewrite_mode=rewrite_mode,
            top_k=top_k,
            rerank_candidates=args.rerank_candidates,
        )

    if not items:
        print("No questions found to sweep.")
        return 1

    results = sweep_thresholds(items, thresholds)
    print(format_sweep_table(results))
    return 0


def main() -> None:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_async_main(args)))


if __name__ == "__main__":
    main()
