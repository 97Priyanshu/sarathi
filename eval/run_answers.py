"""End-to-end answer evaluation runner with Gemini LLM-as-judge."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.observability import estimate_cost_usd
from app.db.session import async_session_factory, engine
from app.ingest.embed import GeminiEmbedder
from app.llm.gemini import GeminiLLM, GeneratedAnswer, TokenUsage
from app.llm.prompt import abstain_message, extract_citations, find_invalid_citations
from app.retrieval.rerank import RerankerMode, get_reranker
from app.retrieval.rewrite import HistoryTurn as RewriteHistoryTurn
from app.retrieval.rewrite import QueryRewriter, RewriteMode
from app.retrieval.search import (
    QUERY_TASK_TYPE,
    RetrievalMode,
    RetrievalResult,
    RetrievedChunk,
    retrieve_and_rerank,
    should_abstain,
)
from eval.run_retrieval import (
    DEFAULT_RESULTS_DIR,
    LatencyStats,
    _fmt_metric,
    _mean,
    get_git_commit,
    percentile,
)
from eval.schema import EvalQuestion, load_questions

DEFAULT_DATASET_PATH = Path("eval/questions.jsonl")
SAMPLE_DATASET_PATH = Path("eval/questions.sample.jsonl")
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

RetrieveFn = Callable[[EvalQuestion, int], Awaitable[RetrievalResult]]
GenerateFn = Callable[[str, Sequence[RetrievedChunk]], Awaitable[GeneratedAnswer]]


class ClaimVerdict(BaseModel):
    """Single atomic claim extracted from an answer and its support verdict."""

    claim: str
    supported: bool
    reason: str = ""


class JudgeLLMOutput(BaseModel):
    """Strict JSON schema expected from the Gemini judge."""

    claims: list[ClaimVerdict] = Field(default_factory=list)
    faithfulness: float = Field(ge=0.0, le=1.0)
    faithfulness_reason: str = ""
    answer_correctness: float | None = None
    correctness_reason: str = ""
    answer_relevancy: int = Field(ge=1, le=5)
    relevancy_reason: str = ""

    @field_validator("answer_correctness")
    @classmethod
    def _validate_correctness(cls, value: float | None) -> float | None:
        if value is None:
            return None
        allowed = (0.0, 0.5, 1.0)
        closest = min(allowed, key=lambda x: abs(x - float(value)))
        if abs(closest - float(value)) > 0.05:
            raise ValueError(f"answer_correctness must be 0, 0.5, or 1; got {value}")
        return closest


@dataclass(frozen=True)
class JudgeResult:
    """Normalized judge decision stored per question."""

    model: str
    faithfulness: float | None
    faithfulness_reason: str
    claims: list[dict[str, Any]]
    answer_correctness: float | None
    correctness_reason: str
    answer_relevancy: int | None
    relevancy_reason: str


@dataclass(frozen=True)
class AnswerEvalRecord:
    """Complete per-question end-to-end evaluation record."""

    id: str
    question: str
    language: str
    answerable: bool
    reference_answer: str
    answer: str
    abstained: bool
    top_score: float | None
    cited_indices: list[int]
    invalid_citations: list[int]
    citation_valid: bool
    cited_sources: list[dict[str, Any]]
    latencies_ms: dict[str, float]
    tokens: dict[str, int | None]
    judge: dict[str, Any]


@dataclass(frozen=True)
class AnswerGroupMetrics:
    """Aggregated answer and abstention metrics for a slice of questions."""

    total: int
    answerable_count: int
    unanswerable_count: int
    faithfulness: float | None
    answer_correctness: float | None
    answer_relevancy: float | None
    citation_validity_rate: float | None
    abstain_rate: float | None
    false_abstain_rate: float | None


def resolve_judge_model(
    generator_model: str,
    judge_model: str | None = None,
) -> str:
    """Return configured JUDGE_MODEL if non-empty, else fall back to generator_model."""
    if judge_model is not None and judge_model.strip():
        return judge_model.strip()
    configured = get_settings().JUDGE_MODEL.strip()
    if configured:
        return configured
    return generator_model


def resolve_dataset_path(dataset: Path | None) -> Path:
    """Resolve dataset path, falling back to sample dataset when default is absent."""
    if dataset is not None:
        return dataset
    if DEFAULT_DATASET_PATH.is_file():
        return DEFAULT_DATASET_PATH
    return SAMPLE_DATASET_PATH


def _build_judge_prompt(
    question: str,
    answer: str,
    cited_sources: Sequence[dict[str, Any]],
    reference_answer: str,
) -> str:
    if cited_sources:
        sources_text = "\n\n".join(
            f"[{src['index']}] Title: {src['title']} | Page: {src['page']}\n{src['text']}"
            for src in cited_sources
        )
    else:
        sources_text = "(none — no valid sources were cited)"

    ref_text = reference_answer.strip() if reference_answer.strip() else "(not provided)"

    return (
        "You are a strict, impartial RAG evaluation judge.\n"
        "Evaluate the assistant's answer using ONLY the cited sources and reference answer.\n\n"
        "Tasks:\n"
        "1. faithfulness: Split the assistant's answer into atomic factual claims. "
        "For each claim, set supported=true ONLY if it is directly supported by the "
        "Cited Sources below (do NOT use outside knowledge). "
        "Set faithfulness to the fraction of supported claims (0.0 to 1.0). "
        "If no valid sources were cited and the answer makes factual claims, faithfulness is 0.0.\n"
        "2. answer_correctness: Compare the assistant's answer against the Reference Answer "
        "if provided. Score strictly as 0, 0.5, or 1:\n"
        "   - 1: Accurate and complete with respect to the reference answer.\n"
        "   - 0.5: Partially correct or missing key details.\n"
        "   - 0: Incorrect, contradictory, or ungrounded.\n"
        "   If Reference Answer is '(not provided)', set answer_correctness to null.\n"
        "   Provide a concise one-line correctness_reason.\n"
        "3. answer_relevancy: Score 1 to 5 (integer) on how directly and helpfully "
        "the answer addresses the User Question "
        "(1=irrelevant, 5=directly and completely answers).\n\n"
        "Return ONLY valid JSON matching this exact schema:\n"
        "{\n"
        '  "claims": [{"claim": "...", "supported": true, "reason": "..."}],\n'
        '  "faithfulness": 1.0,\n'
        '  "faithfulness_reason": "one-line summary",\n'
        '  "answer_correctness": 1.0,\n'
        '  "correctness_reason": "one-line reason",\n'
        '  "answer_relevancy": 5,\n'
        '  "relevancy_reason": "one-line reason"\n'
        "}\n\n"
        f"User Question: {question}\n\n"
        f"Assistant Answer: {answer}\n\n"
        f"Cited Sources:\n{sources_text}\n\n"
        f"Reference Answer: {ref_text}"
    )


def parse_judge_response(raw_text: str) -> JudgeLLMOutput:
    """Parse and validate strict JSON output from the Gemini judge."""
    cleaned = _FENCE_RE.sub("", raw_text.strip()).strip()
    data = json.loads(cleaned)
    parsed = JudgeLLMOutput.model_validate(data)
    if parsed.claims:
        supported = sum(1 for c in parsed.claims if c.supported)
        recomputed = round(supported / len(parsed.claims), 4)
        parsed = parsed.model_copy(update={"faithfulness": recomputed})
    return parsed


class GeminiJudge:
    """LLM-as-judge using Gemini with strict JSON output and temperature 0."""

    def __init__(
        self,
        client: genai.Client | None = None,
        model: str | None = None,
        temperature: float = 0.0,
    ) -> None:
        settings = get_settings()
        self.model = resolve_judge_model(settings.LLM_MODEL, model)
        self.temperature = temperature
        self._client = client or genai.Client(api_key=settings.GEMINI_API_KEY)

    async def judge(
        self,
        question: EvalQuestion,
        answer: str,
        cited_sources: Sequence[dict[str, Any]],
    ) -> JudgeResult:
        """Judge a non-abstained answer on faithfulness, correctness, and relevancy."""
        prompt = _build_judge_prompt(
            question=question.question,
            answer=answer,
            cited_sources=cited_sources,
            reference_answer=question.reference_answer,
        )
        config = types.GenerateContentConfig(
            temperature=self.temperature,
            response_mime_type="application/json",
        )
        response = await self._client.aio.models.generate_content(
            model=self.model,
            contents=prompt,
            config=config,
        )
        raw_text = getattr(response, "text", None) or ""
        parsed = parse_judge_response(raw_text)

        faithfulness = 0.0 if not cited_sources and parsed.claims else parsed.faithfulness
        correctness = parsed.answer_correctness
        correctness_reason = parsed.correctness_reason.strip()
        if not question.answerable and not question.reference_answer.strip():
            correctness = 0.0
            correctness_reason = "Failed to abstain on an unanswerable question."

        return JudgeResult(
            model=self.model,
            faithfulness=faithfulness,
            faithfulness_reason=parsed.faithfulness_reason.strip(),
            claims=[c.model_dump() for c in parsed.claims],
            answer_correctness=correctness,
            correctness_reason=correctness_reason,
            answer_relevancy=parsed.answer_relevancy,
            relevancy_reason=parsed.relevancy_reason.strip(),
        )


def _abstained_judge_result(question: EvalQuestion, judge_model: str) -> JudgeResult:
    if not question.answerable:
        return JudgeResult(
            model=judge_model,
            faithfulness=None,
            faithfulness_reason="Abstained on unanswerable question.",
            claims=[],
            answer_correctness=1.0,
            correctness_reason="Correctly abstained on unanswerable question.",
            answer_relevancy=None,
            relevancy_reason="Abstained on unanswerable question.",
        )
    return JudgeResult(
        model=judge_model,
        faithfulness=None,
        faithfulness_reason="False abstention on answerable question.",
        claims=[],
        answer_correctness=0.0,
        correctness_reason="False abstention: pipeline abstained on an answerable question.",
        answer_relevancy=1,
        relevancy_reason="Abstained instead of answering an answerable question.",
    )


def _collect_cited_sources(
    chunks: Sequence[RetrievedChunk],
    cited_indices: Sequence[int],
) -> list[dict[str, Any]]:
    """Return unique cited source payloads in order of first citation."""
    seen: set[int] = set()
    sources: list[dict[str, Any]] = []
    for idx in cited_indices:
        if idx in seen or idx < 1 or idx > len(chunks):
            continue
        seen.add(idx)
        chunk = chunks[idx - 1]
        sources.append(
            {
                "index": idx,
                "chunk_id": str(chunk.chunk_id),
                "title": chunk.title,
                "file_name": chunk.file_name,
                "page": chunk.page,
                "score": round(chunk.score, 6),
                "source_url": chunk.source_url,
                "text": chunk.text,
            }
        )
    return sources


def aggregate_answer_group(records: Sequence[AnswerEvalRecord]) -> AnswerGroupMetrics:
    """Aggregate answer quality, citation validity, and abstention metrics."""
    ans = [r for r in records if r.answerable]
    unans = [r for r in records if not r.answerable]
    non_abstained = [r for r in records if not r.abstained]

    faithfulness = _mean([r.judge["faithfulness"] for r in non_abstained])
    correctness = _mean([r.judge["answer_correctness"] for r in records])
    relevancy = _mean(
        [
            float(r.judge["answer_relevancy"])
            if r.judge["answer_relevancy"] is not None
            else None
            for r in records
        ]
    )
    citation_validity_rate = (
        sum(1.0 for r in non_abstained if r.citation_valid) / len(non_abstained)
        if non_abstained
        else None
    )
    abstain_rate = (
        sum(1.0 for r in unans if r.abstained) / len(unans) if unans else None
    )
    false_abstain_rate = (
        sum(1.0 for r in ans if r.abstained) / len(ans) if ans else None
    )

    return AnswerGroupMetrics(
        total=len(records),
        answerable_count=len(ans),
        unanswerable_count=len(unans),
        faithfulness=faithfulness,
        answer_correctness=correctness,
        answer_relevancy=relevancy,
        citation_validity_rate=citation_validity_rate,
        abstain_rate=abstain_rate,
        false_abstain_rate=false_abstain_rate,
    )


async def evaluate_answers(
    questions: Sequence[EvalQuestion],
    retrieve_fn: RetrieveFn,
    generate_fn: GenerateFn,
    judge: GeminiJudge,
    *,
    top_k: int,
    min_score: float,
    label: str,
    dataset_path: Path,
    generator_model: str,
    mode: RetrievalMode = "hybrid",
    reranker_mode: RerankerMode = "none",
    rewrite_mode: RewriteMode = "auto",
    chunk_set: str = "default",
) -> tuple[list[AnswerEvalRecord], dict[str, Any]]:
    """Run end-to-end answer generation and LLM-as-judge evaluation."""
    records: list[AnswerEvalRecord] = []

    for q in questions:
        t_start = time.perf_counter()
        ret = await retrieve_fn(q, top_k)
        chunks = ret.chunks
        top_score = (
            ret.max_raw_score
            if (ret.max_raw_score is not None and not ret.reranker_active)
            else max((c.score for c in chunks), default=None)
        )
        abstained = should_abstain(
            chunks,
            min_score=min_score,
            reranker_active=ret.reranker_active,
            score_override=ret.max_raw_score,
        )

        if abstained:
            answer = abstain_message(q.question)
            llm_ms = 0.0
            tokens = TokenUsage(input_tokens=0, output_tokens=0, total_tokens=0)
            cited_indices: list[int] = []
            invalid_citations: list[int] = []
            citation_valid = True
            cited_sources: list[dict[str, Any]] = []
            t_judge = time.perf_counter()
            judge_res = _abstained_judge_result(q, judge.model)
            judge_ms = (time.perf_counter() - t_judge) * 1000.0
        else:
            answer_question = ret.standalone_question or q.question
            t_llm = time.perf_counter()
            generated = await generate_fn(answer_question, chunks)
            llm_ms = (time.perf_counter() - t_llm) * 1000.0
            answer = generated.text
            tokens = generated.usage
            cited_indices = extract_citations(answer)
            invalid_citations = find_invalid_citations(answer, len(chunks))
            citation_valid = len(invalid_citations) == 0
            cited_sources = _collect_cited_sources(chunks, cited_indices)
            t_judge = time.perf_counter()
            judge_res = await judge.judge(q, answer, cited_sources)
            judge_ms = (time.perf_counter() - t_judge) * 1000.0

        total_ms = (time.perf_counter() - t_start) * 1000.0
        latencies_ms = {
            "rewrite": round(ret.rewrite_ms, 2),
            "retrieval": round(ret.retrieval_ms, 2),
            "rerank": round(ret.rerank_ms, 2),
            "llm": round(llm_ms, 2),
            "judge": round(judge_ms, 2),
            "total": round(total_ms, 2),
        }

        records.append(
            AnswerEvalRecord(
                id=q.id,
                question=q.question,
                language=q.language,
                answerable=q.answerable,
                reference_answer=q.reference_answer,
                answer=answer,
                abstained=abstained,
                top_score=round(top_score, 6) if top_score is not None else None,
                cited_indices=cited_indices,
                invalid_citations=invalid_citations,
                citation_valid=citation_valid,
                cited_sources=cited_sources,
                latencies_ms=latencies_ms,
                tokens=asdict(tokens),
                judge=asdict(judge_res),
            )
        )

    overall = aggregate_answer_group(records)
    by_language: dict[str, dict[str, Any]] = {}
    for lang in ("hi", "en", "hinglish"):
        subset = [r for r in records if r.language == lang]
        if subset:
            by_language[lang] = asdict(aggregate_answer_group(subset))

    latency_summary = {
        stage: asdict(
            LatencyStats(
                p50_ms=percentile([r.latencies_ms[stage] for r in records], 50),
                p95_ms=percentile([r.latencies_ms[stage] for r in records], 95),
            )
        )
        for stage in ("rewrite", "retrieval", "rerank", "llm", "judge", "total")
    }
    pipeline_latencies = [
        r.latencies_ms["rewrite"]
        + r.latencies_ms["retrieval"]
        + r.latencies_ms["rerank"]
        + r.latencies_ms["llm"]
        for r in records
    ]
    latency_summary["pipeline"] = asdict(
        LatencyStats(
            p50_ms=percentile(pipeline_latencies, 50),
            p95_ms=percentile(pipeline_latencies, 95),
        )
    )

    input_tokens = sum(r.tokens["input_tokens"] or 0 for r in records)
    output_tokens = sum(r.tokens["output_tokens"] or 0 for r in records)
    total_tokens = sum(r.tokens["total_tokens"] or 0 for r in records)
    total_cost_usd = estimate_cost_usd(input_tokens, output_tokens) or 0.0
    cost_per_question_usd = round(total_cost_usd / len(records), 8) if records else 0.0

    summary: dict[str, Any] = {
        "label": label,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "git_commit": get_git_commit(),
        "config": {
            "mode": mode,
            "reranker": reranker_mode,
            "rewrite": rewrite_mode,
            "chunk_set": chunk_set,
            "generator_model": generator_model,
            "judge_model": judge.model,
            "top_k": top_k,
            "min_score": min_score,
            "dataset_path": str(dataset_path).replace("\\", "/"),
        },
        "overall": asdict(overall),
        "by_language": by_language,
        "latency_ms": latency_summary,
        "tokens": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
        },
        "cost": {
            "total_usd": total_cost_usd,
            "per_question_usd": cost_per_question_usd,
        },
    }
    return records, summary


def render_markdown_summary(
    summary: dict[str, Any],
    jsonl_path: Path | None = None,
) -> str:
    """Render end-to-end answer evaluation summary as Markdown."""
    cfg = summary["config"]
    lines = [
        f"# Answer Evaluation: {summary['label']}",
        "",
        f"- **Timestamp:** {summary['timestamp']}",
        f"- **Git commit:** `{summary['git_commit']}`",
        f"- **Dataset:** `{cfg['dataset_path']}`",
        (
            f"- **Models:** generator=`{cfg['generator_model']}`, "
            f"judge=`{cfg['judge_model']}`"
        ),
        (
            f"- **Config:** mode=`{cfg['mode']}`, reranker=`{cfg['reranker']}`, "
            f"rewrite=`{cfg['rewrite']}`, chunk_set=`{cfg.get('chunk_set', 'default')}`, "
            f"top_k={cfg['top_k']}, min_score={cfg['min_score']}"
        ),
    ]
    if jsonl_path is not None:
        lines.append(f"- **Per-question decisions:** `{str(jsonl_path).replace('\\', '/')}`")

    lines.extend(
        [
            "",
            "## Quality Metrics",
            "",
            (
                "| Slice | N (Ans/Unans) | Faithfulness | Correctness | "
                "Relevancy (1-5) | Citation Valid | Abstain | False-Abstain |"
            ),
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )

    def _row(name: str, m: dict[str, Any]) -> str:
        counts = f"{m['total']} ({m['answerable_count']}/{m['unanswerable_count']})"
        return (
            f"| {name} | {counts} | {_fmt_metric(m['faithfulness'])} | "
            f"{_fmt_metric(m['answer_correctness'])} | "
            f"{_fmt_metric(m['answer_relevancy'])} | "
            f"{_fmt_metric(m['citation_validity_rate'])} | "
            f"{_fmt_metric(m['abstain_rate'])} | "
            f"{_fmt_metric(m['false_abstain_rate'])} |"
        )

    lines.append(_row("overall", summary["overall"]))
    for lang, metrics in summary["by_language"].items():
        lines.append(_row(lang, metrics))

    lat = summary["latency_ms"]
    lines.extend(
        [
            "",
            "## Per-Stage Latency (ms)",
            "",
            "| Stage | p50 (ms) | p95 (ms) |",
            "| --- | --- | --- |",
        ]
    )
    for stage in ("rewrite", "retrieval", "rerank", "llm", "judge", "total"):
        s = lat[stage]
        lines.append(f"| {stage} | {s['p50_ms']:.1f} | {s['p95_ms']:.1f} |")

    tok = summary["tokens"]
    lines.extend(
        [
            "",
            "## Token Usage (Generator)",
            "",
            f"- **Input tokens:** {tok['input_tokens']}",
            f"- **Output tokens:** {tok['output_tokens']}",
            f"- **Total tokens:** {tok['total_tokens']}",
            "",
        ]
    )
    return "\n".join(lines)


def save_answer_results(
    records: Sequence[AnswerEvalRecord],
    summary: dict[str, Any],
    results_dir: Path,
    timestamp_str: str | None = None,
) -> tuple[Path, Path]:
    """Save per-question JSONL decisions and Markdown summary to results_dir."""
    results_dir.mkdir(parents=True, exist_ok=True)
    ts = timestamp_str or datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_label = re.sub(r"[^A-Za-z0-9_-]+", "_", summary["label"]).strip("_") or "answers"
    stem = f"{ts}_{safe_label}"

    jsonl_path = results_dir / f"{stem}.jsonl"
    md_path = results_dir / f"{stem}.md"

    jsonl_lines = [
        json.dumps(asdict(rec), ensure_ascii=False)
        for rec in records
    ]
    jsonl_path.write_text("\n".join(jsonl_lines) + ("\n" if jsonl_lines else ""), encoding="utf-8")
    md_path.write_text(
        render_markdown_summary(summary, jsonl_path=jsonl_path),
        encoding="utf-8",
    )
    return jsonl_path, md_path


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for end-to-end answer evaluation."""
    parser = argparse.ArgumentParser(
        prog="python -m eval.run_answers",
        description="Run end-to-end RAG answer evaluation with Gemini LLM-as-judge.",
    )
    parser.add_argument(
        "--label",
        default=None,
        help="Short run label for output filenames (defaults to <mode>_<reranker>_<rewrite>).",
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
        help="Directory for saving JSONL and Markdown results (default: eval/results).",
    )
    parser.add_argument("--top-k", type=int, default=None, help="Override TOP_K / RERANK_TOP_K.")
    parser.add_argument(
        "--min-score",
        type=float,
        default=None,
        help="Override MIN_VECTOR_SCORE / MIN_RERANK_SCORE.",
    )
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
        "--rerank-candidates",
        type=int,
        default=None,
        help="Override RERANK_CANDIDATES from settings.",
    )
    parser.add_argument(
        "--rewrite",
        choices=["off", "auto", "always"],
        default=None,
        help="Query rewrite mode (default: REWRITE from settings).",
    )
    parser.add_argument(
        "--chunk-set",
        default=None,
        help="Filter chunks by chunk_set name (default: CHUNK_SET from settings).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Generator LLM temperature (default: 0.2).",
    )
    parser.add_argument(
        "--judge-model",
        default=None,
        help="Override JUDGE_MODEL (falls back to JUDGE_MODEL env or LLM_MODEL).",
    )
    return parser


async def _run_with_db(
    questions: Sequence[EvalQuestion],
    session: AsyncSession,
    *,
    top_k: int,
    min_score: float,
    label: str,
    dataset_path: Path,
    mode: RetrievalMode,
    reranker_mode: RerankerMode,
    rerank_candidates: int | None,
    rewrite_mode: RewriteMode,
    judge_model: str | None,
    chunk_set: str = "default",
    temperature: float | None = None,
) -> tuple[list[AnswerEvalRecord], dict[str, Any]]:
    settings = get_settings()
    embedder = GeminiEmbedder(task_type=QUERY_TASK_TYPE) if mode in ("vector", "hybrid") else None
    reranker = get_reranker(reranker_mode)
    rewriter = QueryRewriter()
    llm = GeminiLLM(temperature=temperature if temperature is not None else 0.2)
    judge = GeminiJudge(model=resolve_judge_model(llm.model, judge_model))

    async def _retrieve(q: EvalQuestion, k: int) -> RetrievalResult:
        history = (
            [RewriteHistoryTurn(role=t.role, content=t.content) for t in q.history]
            if q.history
            else None
        )
        return await retrieve_and_rerank(
            session,
            q.question,
            top_k=k,
            mode=mode,
            embedder=embedder,
            reranker=reranker,
            reranker_mode=reranker_mode,
            rerank_candidates=rerank_candidates,
            history=history,
            rewrite_mode=rewrite_mode,
            rewriter=rewriter,
            chunk_set=chunk_set,
        )

    async def _generate(question_text: str, chunks: Sequence[RetrievedChunk]) -> GeneratedAnswer:
        return await llm.generate_answer_with_usage(question_text, chunks)

    return await evaluate_answers(
        questions=questions,
        retrieve_fn=_retrieve,
        generate_fn=_generate,
        judge=judge,
        top_k=top_k,
        min_score=min_score,
        label=label,
        dataset_path=dataset_path,
        generator_model=llm.model or settings.LLM_MODEL,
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

    dataset_path = resolve_dataset_path(args.dataset)
    if args.dataset is None and dataset_path == SAMPLE_DATASET_PATH:
        print(f"Note: {DEFAULT_DATASET_PATH} not found; using {SAMPLE_DATASET_PATH}")

    questions = load_questions(dataset_path)
    if not questions:
        print(f"No questions found in {dataset_path}")
        return 1

    try:
        async with async_session_factory() as session:
            records, summary = await _run_with_db(
                questions=questions,
                session=session,
                top_k=top_k,
                min_score=min_score,
                label=label,
                dataset_path=dataset_path,
                mode=mode,
                reranker_mode=reranker_mode,
                rerank_candidates=args.rerank_candidates,
                rewrite_mode=rewrite_mode,
                judge_model=args.judge_model,
                chunk_set=chunk_set,
                temperature=args.temperature,
            )
    finally:
        await engine.dispose()

    jsonl_path, md_path = save_answer_results(records, summary, args.results_dir)
    print(render_markdown_summary(summary, jsonl_path=jsonl_path))
    print(f"Saved JSONL decisions: {jsonl_path}")
    print(f"Saved Markdown summary: {md_path}")
    return 0


def main() -> None:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_async_main(args)))


if __name__ == "__main__":
    main()
