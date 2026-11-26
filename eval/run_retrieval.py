"""Retrieval-only evaluation runner for Sarathi."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import subprocess
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.session import async_session_factory, engine
from app.ingest.embed import GeminiEmbedder
from app.retrieval.fusion import reciprocal_rank_fusion, reciprocal_rank_fusion_many
from app.retrieval.keyword import search_keyword
from app.retrieval.rerank import RerankerMode, get_reranker
from app.retrieval.rewrite import (
    QueryRewriter,
    RewriteMode,
    RewriteResult,
    needs_rewrite,
)
from app.retrieval.search import RetrievalMode
from app.retrieval.vector import (
    QUERY_TASK_TYPE,
    RetrievedChunk,
    embed_query,
    search_chunks,
    should_abstain,
)
from eval.schema import EvalQuestion, load_questions

DEFAULT_DATASET_PATH = Path("eval/questions.jsonl")
DEFAULT_RESULTS_DIR = Path("eval/results")

EmbedFn = Callable[[str], Awaitable[list[float]]]
SearchFn = Callable[[list[float], int], Awaitable[list[RetrievedChunk]]]
RetrieveFn = Callable[
    [str, int],
    Awaitable[
        tuple[list[RetrievedChunk], float, float]
        | tuple[list[RetrievedChunk], float, float, float]
    ],
]
RetrieveQuestionFn = Callable[
    [EvalQuestion, int],
    Awaitable[tuple[list[RetrievedChunk], float, float, float, float]],
]


@dataclass(frozen=True)
class QuestionResult:
    """Per-question evaluation outcome and stage timings."""

    id: str
    language: str
    answerable: bool
    abstained: bool
    top_score: float | None
    hit_at_1: float | None
    hit_at_3: float | None
    hit_at_5: float | None
    mrr: float | None
    recall_at_5: float | None
    embed_ms: float
    search_ms: float
    total_ms: float
    rerank_ms: float = 0.0
    rewrite_ms: float = 0.0


@dataclass(frozen=True)
class GroupMetrics:
    """Aggregated retrieval and abstention metrics for a slice of questions."""

    total: int
    answerable_count: int
    unanswerable_count: int
    hit_at_1: float | None
    hit_at_3: float | None
    hit_at_5: float | None
    mrr: float | None
    recall_at_5: float | None
    abstain_rate: float | None
    false_abstain_rate: float | None


@dataclass(frozen=True)
class LatencyStats:
    """p50 and p95 latency summary in milliseconds."""

    p50_ms: float
    p95_ms: float


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute percentile (0-100) using linear interpolation."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return float(ordered[lo])
    weight = rank - lo
    return float(ordered[lo] * (1.0 - weight) + ordered[hi] * weight)


def get_git_commit() -> str:
    """Return short git HEAD commit hash, or 'unknown' if unavailable."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        commit = proc.stdout.strip()
        return commit if proc.returncode == 0 and commit else "unknown"
    except Exception:
        return "unknown"


def _normalize_file(name: str) -> str:
    return name.strip().replace("\\", "/")


def score_question(
    question: EvalQuestion,
    chunks: Sequence[RetrievedChunk],
    min_score: float,
    embed_ms: float,
    search_ms: float,
    rerank_ms: float = 0.0,
    rewrite_ms: float = 0.0,
) -> QuestionResult:
    """Compute retrieval and abstention metrics for a single question."""
    abstained = should_abstain(list(chunks), min_score=min_score)
    top_score = max((c.score for c in chunks), default=None)
    total_ms = embed_ms + search_ms + rerank_ms + rewrite_ms

    if not question.answerable:
        return QuestionResult(
            id=question.id,
            language=question.language,
            answerable=False,
            abstained=abstained,
            top_score=top_score,
            hit_at_1=None,
            hit_at_3=None,
            hit_at_5=None,
            mrr=None,
            recall_at_5=None,
            embed_ms=embed_ms,
            search_ms=search_ms,
            rerank_ms=rerank_ms,
            rewrite_ms=rewrite_ms,
            total_ms=total_ms,
        )

    gold_pairs = {
        (_normalize_file(fname), page)
        for fname in question.gold_file_names
        for page in question.gold_pages
    }
    retrieved_pairs = [(_normalize_file(c.file_name), c.page) for c in chunks]

    def _hit_at(k: int) -> float:
        return 1.0 if any(pair in gold_pairs for pair in retrieved_pairs[:k]) else 0.0

    mrr = 0.0
    for idx, pair in enumerate(retrieved_pairs, start=1):
        if pair in gold_pairs:
            mrr = 1.0 / idx
            break

    matched_at_5 = set(retrieved_pairs[:5]) & gold_pairs
    recall_at_5 = len(matched_at_5) / len(gold_pairs) if gold_pairs else 0.0

    return QuestionResult(
        id=question.id,
        language=question.language,
        answerable=True,
        abstained=abstained,
        top_score=top_score,
        hit_at_1=_hit_at(1),
        hit_at_3=_hit_at(3),
        hit_at_5=_hit_at(5),
        mrr=mrr,
        recall_at_5=recall_at_5,
        embed_ms=embed_ms,
        search_ms=search_ms,
        rerank_ms=rerank_ms,
        rewrite_ms=rewrite_ms,
        total_ms=total_ms,
    )


def _mean(values: Sequence[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    if not present:
        return None
    return sum(present) / len(present)


def aggregate_group(results: Sequence[QuestionResult]) -> GroupMetrics:
    """Aggregate metrics over a group of QuestionResult items."""
    ans = [r for r in results if r.answerable]
    unans = [r for r in results if not r.answerable]

    abstain_rate = (
        sum(1 for r in unans if r.abstained) / len(unans) if unans else None
    )
    false_abstain_rate = (
        sum(1 for r in ans if r.abstained) / len(ans) if ans else None
    )

    return GroupMetrics(
        total=len(results),
        answerable_count=len(ans),
        unanswerable_count=len(unans),
        hit_at_1=_mean([r.hit_at_1 for r in ans]),
        hit_at_3=_mean([r.hit_at_3 for r in ans]),
        hit_at_5=_mean([r.hit_at_5 for r in ans]),
        mrr=_mean([r.mrr for r in ans]),
        recall_at_5=_mean([r.recall_at_5 for r in ans]),
        abstain_rate=abstain_rate,
        false_abstain_rate=false_abstain_rate,
    )


async def evaluate_retrieval(
    questions: Sequence[EvalQuestion],
    embed_fn: EmbedFn | None,
    search_fn: SearchFn | None,
    top_k: int,
    min_score: float,
    label: str,
    dataset_path: Path,
    config_override: dict[str, Any] | None = None,
    retrieve_fn: RetrieveFn | None = None,
    mode: RetrievalMode = "vector",
    reranker_mode: RerankerMode = "none",
    rewrite_mode: RewriteMode = "off",
    retrieve_question_fn: RetrieveQuestionFn | None = None,
    chunk_set: str = "default",
) -> dict[str, Any]:
    """Run retrieval evaluation across all questions and return structured report."""
    per_question: list[QuestionResult] = []

    for q in questions:
        rerank_ms = 0.0
        rewrite_ms = 0.0
        if retrieve_question_fn is not None:
            chunks, embed_ms, search_ms, rerank_ms, rewrite_ms = await retrieve_question_fn(
                q, top_k
            )
        elif retrieve_fn is not None:
            res = await retrieve_fn(q.question, top_k)
            if len(res) == 4:
                chunks, embed_ms, search_ms, rerank_ms = res
            else:
                chunks, embed_ms, search_ms = res
        else:
            if embed_fn is None or search_fn is None:
                raise ValueError("embed_fn and search_fn are required when retrieve_fn is None")
            t0 = time.perf_counter()
            query_vec = await embed_fn(q.question)
            t1 = time.perf_counter()
            chunks = await search_fn(query_vec, top_k)
            t2 = time.perf_counter()
            embed_ms = (t1 - t0) * 1000.0
            search_ms = (t2 - t1) * 1000.0

        per_question.append(
            score_question(
                q,
                chunks=chunks,
                min_score=min_score,
                embed_ms=embed_ms,
                search_ms=search_ms,
                rerank_ms=rerank_ms,
                rewrite_ms=rewrite_ms,
            )
        )

    overall = aggregate_group(per_question)
    by_language: dict[str, dict[str, Any]] = {}
    for lang in ("hi", "en", "hinglish"):
        subset = [r for r in per_question if r.language == lang]
        if subset:
            by_language[lang] = asdict(aggregate_group(subset))

    latency = {
        "embed": asdict(
            LatencyStats(
                p50_ms=percentile([r.embed_ms for r in per_question], 50),
                p95_ms=percentile([r.embed_ms for r in per_question], 95),
            )
        ),
        "search": asdict(
            LatencyStats(
                p50_ms=percentile([r.search_ms for r in per_question], 50),
                p95_ms=percentile([r.search_ms for r in per_question], 95),
            )
        ),
        "rerank": asdict(
            LatencyStats(
                p50_ms=percentile([r.rerank_ms for r in per_question], 50),
                p95_ms=percentile([r.rerank_ms for r in per_question], 95),
            )
        ),
        "rewrite": asdict(
            LatencyStats(
                p50_ms=percentile([r.rewrite_ms for r in per_question], 50),
                p95_ms=percentile([r.rewrite_ms for r in per_question], 95),
            )
        ),
        "total": asdict(
            LatencyStats(
                p50_ms=percentile([r.total_ms for r in per_question], 50),
                p95_ms=percentile([r.total_ms for r in per_question], 95),
            )
        ),
    }

    settings = get_settings()
    config = config_override or {
        "mode": mode,
        "reranker": reranker_mode,
        "rewrite": rewrite_mode,
        "chunk_set": chunk_set,
        "embedding_model": settings.EMBEDDING_MODEL,
        "embedding_dim": settings.EMBEDDING_DIM,
        "top_k": top_k,
        "min_score": min_score,
        "dataset_path": str(dataset_path).replace("\\", "/"),
    }

    return {
        "label": label,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "git_commit": get_git_commit(),
        "config": config,
        "overall": asdict(overall),
        "by_language": by_language,
        "latency_ms": latency,
        "questions": [asdict(r) for r in per_question],
    }


def _fmt_metric(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.3f}"


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render evaluation summary tables and metadata as Markdown."""
    cfg = report["config"]
    lines = [
        f"# Retrieval Evaluation: {report['label']}",
        "",
        f"- **Timestamp:** {report['timestamp']}",
        f"- **Git commit:** `{report['git_commit']}`",
        f"- **Dataset:** `{cfg.get('dataset_path', '')}`",
        (
            f"- **Config:** mode=`{cfg.get('mode', 'vector')}`, "
            f"reranker=`{cfg.get('reranker', 'none')}`, "
            f"rewrite=`{cfg.get('rewrite', 'off')}`, "
            f"chunk_set=`{cfg.get('chunk_set', 'default')}`, "
            f"embedding_model=`{cfg.get('embedding_model')}`, "
            f"dim={cfg.get('embedding_dim')}, top_k={cfg.get('top_k')}, "
            f"min_score={cfg.get('min_score')}"
        ),
        "",
        "## Metrics",
        "",
        (
            "| Slice | N (Ans/Unans) | Hit@1 | Hit@3 | Hit@5 | "
            "MRR | Recall@5 | Abstain | False-Abstain |"
        ),
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    def _row(name: str, m: dict[str, Any]) -> str:
        counts = f"{m['total']} ({m['answerable_count']}/{m['unanswerable_count']})"
        return (
            f"| {name} | {counts} | {_fmt_metric(m['hit_at_1'])} | "
            f"{_fmt_metric(m['hit_at_3'])} | {_fmt_metric(m['hit_at_5'])} | "
            f"{_fmt_metric(m['mrr'])} | {_fmt_metric(m['recall_at_5'])} | "
            f"{_fmt_metric(m['abstain_rate'])} | {_fmt_metric(m['false_abstain_rate'])} |"
        )

    lines.append(_row("overall", report["overall"]))
    for lang, metrics in report["by_language"].items():
        lines.append(_row(lang, metrics))

    lat = report["latency_ms"]
    rerank_lat = lat.get("rerank", {"p50_ms": 0.0, "p95_ms": 0.0})
    rewrite_lat = lat.get("rewrite", {"p50_ms": 0.0, "p95_ms": 0.0})
    lines.extend(
        [
            "",
            "## Per-Stage Latency (ms)",
            "",
            "| Stage | p50 (ms) | p95 (ms) |",
            "| --- | --- | --- |",
            f"| rewrite | {rewrite_lat['p50_ms']:.1f} | {rewrite_lat['p95_ms']:.1f} |",
            f"| embed | {lat['embed']['p50_ms']:.1f} | {lat['embed']['p95_ms']:.1f} |",
            f"| search | {lat['search']['p50_ms']:.1f} | {lat['search']['p95_ms']:.1f} |",
            f"| rerank | {rerank_lat['p50_ms']:.1f} | {rerank_lat['p95_ms']:.1f} |",
            f"| total | {lat['total']['p50_ms']:.1f} | {lat['total']['p95_ms']:.1f} |",
            "",
        ]
    )
    return "\n".join(lines)


def save_report(
    report: dict[str, Any],
    results_dir: Path,
    timestamp_str: str | None = None,
) -> tuple[Path, Path]:
    """Save JSON and Markdown reports to results_dir/<timestamp>_<label>.{json,md}."""
    results_dir.mkdir(parents=True, exist_ok=True)
    ts = timestamp_str or datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_label = re.sub(r"[^A-Za-z0-9_-]+", "_", report["label"]).strip("_") or "eval"
    stem = f"{ts}_{safe_label}"

    json_path = results_dir / f"{stem}.json"
    md_path = results_dir / f"{stem}.md"

    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    return json_path, md_path


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for retrieval evaluation."""
    parser = argparse.ArgumentParser(
        prog="python -m eval.run_retrieval",
        description="Run retrieval-only evaluation and save JSON + Markdown reports.",
    )
    parser.add_argument(
        "--label",
        default=None,
        help="Short run label for output filenames (defaults to <mode>_<reranker>).",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to evaluation JSONL dataset (default: eval/questions.jsonl).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory for saving result files (default: eval/results).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Override TOP_K / RERANK_TOP_K from settings.",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=None,
        help="Override MIN_VECTOR_SCORE / MIN_RERANK_SCORE from settings.",
    )
    parser.add_argument(
        "--mode",
        choices=["vector", "keyword", "hybrid"],
        default=None,
        help="Retrieval mode: vector, keyword, or hybrid (default: RETRIEVAL_MODE from settings).",
    )
    parser.add_argument(
        "--reranker",
        choices=["none", "cohere", "llm"],
        default=None,
        help="Reranker backend: none, cohere, or llm (default: RERANKER from settings).",
    )
    parser.add_argument(
        "--rerank-candidates",
        type=int,
        default=None,
        help="Override RERANK_CANDIDATES from settings.",
    )
    parser.add_argument(
        "--rewrite",
        choices=["off", "auto", "always"],
        default=None,
        help="Query rewrite mode: off, auto, or always (default: REWRITE from settings).",
    )
    parser.add_argument(
        "--chunk-set",
        default=None,
        help="Filter chunks by chunk_set name (default: CHUNK_SET from settings).",
    )
    return parser


async def _run_with_db(
    questions: Sequence[EvalQuestion],
    session: AsyncSession,
    top_k: int,
    min_score: float,
    label: str,
    dataset_path: Path,
    mode: RetrievalMode = "vector",
    reranker_mode: RerankerMode = "none",
    rerank_candidates: int | None = None,
    rewrite_mode: RewriteMode = "off",
    rewriter: QueryRewriter | None = None,
    chunk_set: str = "default",
) -> dict[str, Any]:
    settings = get_settings()
    embedder = GeminiEmbedder(task_type=QUERY_TASK_TYPE) if mode in ("vector", "hybrid") else None
    reranker_active = reranker_mode != "none"
    reranker = get_reranker(reranker_mode) if reranker_active else None
    cand_limit = rerank_candidates if rerank_candidates is not None else settings.RERANK_CANDIDATES

    async def _retrieve_one(
        query_text: str, retrieval_k: int
    ) -> tuple[list[RetrievedChunk], float, float]:
        if mode == "keyword":
            t0 = time.perf_counter()
            chunks = await search_keyword(
                session, query_text, top_k=retrieval_k, chunk_set=chunk_set
            )
            t1 = time.perf_counter()
            return chunks, 0.0, (t1 - t0) * 1000.0

        assert embedder is not None
        t0 = time.perf_counter()
        query_vec = await embed_query(query_text, embedder=embedder)
        t1 = time.perf_counter()
        if mode == "vector":
            chunks = await search_chunks(
                session, query_vec, top_k=retrieval_k, chunk_set=chunk_set
            )
        else:
            pool = max(settings.HYBRID_CANDIDATE_POOL, retrieval_k)
            vec_results = await search_chunks(
                session, query_vec, top_k=pool, chunk_set=chunk_set
            )
            kw_results = await search_keyword(
                session, query_text, top_k=pool, chunk_set=chunk_set
            )
            chunks = reciprocal_rank_fusion(
                vec_results, kw_results, k=settings.RRF_K, top_k=retrieval_k
            )
        t2 = time.perf_counter()
        return chunks, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0

    async def _retrieve_question(
        q: EvalQuestion, k: int
    ) -> tuple[list[RetrievedChunk], float, float, float, float]:
        t_rw = time.perf_counter()
        if needs_rewrite(q.question, history=q.history, mode=rewrite_mode):
            active_rewriter = rewriter if rewriter is not None else QueryRewriter()
            rw_res = await active_rewriter.rewrite(
                q.question,
                history=q.history,
                mode=rewrite_mode,
            )
        else:
            rw_res = RewriteResult(standalone_question=q.question, variants=[], used_llm=False)
        rewrite_ms = (time.perf_counter() - t_rw) * 1000.0

        queries = rw_res.all_queries() or [q.question]
        retrieval_k = max(cand_limit, k) if reranker_active else k

        per_query_lists: list[list[RetrievedChunk]] = []
        embed_ms = 0.0
        search_ms = 0.0
        for query_text in queries:
            q_chunks, q_embed_ms, q_search_ms = await _retrieve_one(query_text, retrieval_k)
            per_query_lists.append(q_chunks)
            embed_ms += q_embed_ms
            search_ms += q_search_ms

        if len(per_query_lists) == 1:
            chunks = per_query_lists[0]
        else:
            chunks = reciprocal_rank_fusion_many(
                per_query_lists,
                k=settings.RRF_K,
                top_k=retrieval_k,
            )

        rerank_ms = 0.0
        if reranker is not None and chunks:
            t_rr = time.perf_counter()
            chunks = await reranker.rerank(rw_res.standalone_question, chunks, top_k=k)
            rerank_ms = (time.perf_counter() - t_rr) * 1000.0
        else:
            chunks = chunks[:k]

        return chunks, embed_ms, search_ms, rerank_ms, rewrite_ms

    return await evaluate_retrieval(
        questions=questions,
        embed_fn=None,
        search_fn=None,
        top_k=top_k,
        min_score=min_score,
        label=label,
        dataset_path=dataset_path,
        retrieve_question_fn=_retrieve_question,
        mode=mode,
        reranker_mode=reranker_mode,
        rewrite_mode=rewrite_mode,
        chunk_set=chunk_set,
    )


async def _async_main(args: argparse.Namespace) -> int:
    settings = get_settings()
    mode: RetrievalMode = args.mode if args.mode is not None else settings.RETRIEVAL_MODE
    reranker_mode: RerankerMode = args.reranker if args.reranker is not None else settings.RERANKER
    rewrite_mode: RewriteMode = args.rewrite if args.rewrite is not None else settings.REWRITE
    chunk_set: str = args.chunk_set if args.chunk_set is not None else settings.CHUNK_SET
    reranker_active = reranker_mode != "none"

    default_top_k = settings.RERANK_TOP_K if reranker_active else settings.TOP_K
    top_k = args.top_k if args.top_k is not None else default_top_k

    default_min_score = (
        settings.MIN_RERANK_SCORE if reranker_active else settings.MIN_VECTOR_SCORE
    )
    min_score = args.min_score if args.min_score is not None else default_min_score
    label = args.label or f"{mode}_{reranker_mode}_{rewrite_mode}_{chunk_set}"

    questions = load_questions(args.dataset)
    if not questions:
        print(f"No questions found in {args.dataset}")
        return 1

    try:
        async with async_session_factory() as session:
            report = await _run_with_db(
                questions=questions,
                session=session,
                top_k=top_k,
                min_score=min_score,
                label=label,
                dataset_path=args.dataset,
                mode=mode,
                reranker_mode=reranker_mode,
                rerank_candidates=args.rerank_candidates,
                rewrite_mode=rewrite_mode,
                chunk_set=chunk_set,
            )
    finally:
        await engine.dispose()

    md = render_markdown_report(report)
    print(md)
    json_path, md_path = save_report(report, args.results_dir)
    print(f"Saved JSON report: {json_path}")
    print(f"Saved Markdown report: {md_path}")
    return 0


def main() -> None:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_async_main(args)))


if __name__ == "__main__":
    main()
