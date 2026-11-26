"""Unified retrieval entry point supporting vector, keyword, hybrid, and reranking."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.ingest.embed import GeminiEmbedder
from app.retrieval.fusion import reciprocal_rank_fusion, reciprocal_rank_fusion_many
from app.retrieval.keyword import search_keyword
from app.retrieval.rerank import NoopReranker, Reranker, RerankerMode, get_reranker
from app.retrieval.rewrite import (
    HistoryTurn,
    QueryRewriter,
    RewriteMode,
    RewriteResult,
    needs_rewrite,
)
from app.retrieval.vector import (
    QUERY_TASK_TYPE,
    RetrievedChunk,
    should_abstain,
)
from app.retrieval.vector import retrieve_chunks as vector_retrieve_chunks

RetrievalMode = Literal["vector", "keyword", "hybrid"]

__all__ = [
    "QUERY_TASK_TYPE",
    "RetrievalMode",
    "RetrievalResult",
    "RetrievedChunk",
    "retrieve_and_rerank",
    "retrieve_chunks",
    "should_abstain",
]


@dataclass(frozen=True)
class RetrievalResult:
    """Retrieved (and optionally reranked) chunks with stage timings in ms."""

    chunks: list[RetrievedChunk]
    retrieval_ms: float
    rerank_ms: float
    reranker_active: bool
    rewrite_ms: float = 0.0
    standalone_question: str | None = None
    max_raw_score: float | None = None
    rewrite_used_llm: bool = False
    rewrite_input_tokens: int | None = None
    rewrite_output_tokens: int | None = None
    rewrite_total_tokens: int | None = None
    rewrite_model: str | None = None
    rerank_model: str | None = None
    rerank_input_tokens: int | None = None
    rerank_output_tokens: int | None = None
    rerank_total_tokens: int | None = None


async def _retrieve_candidates(
    session: AsyncSession,
    question: str,
    *,
    k: int,
    active_mode: str,
    candidate_pool: int | None,
    rrf_k: int | None,
    embedder: GeminiEmbedder | None,
    chunk_set: str | None = None,
) -> list[RetrievedChunk]:
    settings = get_settings()

    if active_mode == "vector":
        return await vector_retrieve_chunks(
            session,
            question,
            top_k=k,
            embedder=embedder,
            chunk_set=chunk_set,
        )

    if active_mode == "keyword":
        return await search_keyword(session, question, top_k=k, chunk_set=chunk_set)

    if active_mode == "hybrid":
        if not question.strip() or k <= 0:
            return []
        pool = (
            candidate_pool
            if candidate_pool is not None
            else max(settings.HYBRID_CANDIDATE_POOL, k)
        )
        fusion_k = rrf_k if rrf_k is not None else settings.RRF_K
        # Execute sequentially on the shared AsyncSession (asyncpg forbids concurrent queries).
        vec_results = await vector_retrieve_chunks(
            session,
            question,
            top_k=pool,
            embedder=embedder,
            chunk_set=chunk_set,
        )
        kw_results = await search_keyword(session, question, top_k=pool, chunk_set=chunk_set)
        return reciprocal_rank_fusion(vec_results, kw_results, k=fusion_k, top_k=k)

    raise ValueError(f"Unsupported RETRIEVAL_MODE: {active_mode!r}")


async def retrieve_and_rerank(
    session: AsyncSession,
    question: str,
    *,
    top_k: int | None = None,
    mode: RetrievalMode | None = None,
    candidate_pool: int | None = None,
    rrf_k: int | None = None,
    embedder: GeminiEmbedder | None = None,
    reranker: Reranker | None = None,
    reranker_mode: RerankerMode | None = None,
    rerank_candidates: int | None = None,
    history: Sequence[HistoryTurn] | None = None,
    rewrite_mode: RewriteMode | None = None,
    rewriter: QueryRewriter | None = None,
    chunk_set: str | None = None,
) -> RetrievalResult:
    """Retrieve candidates, optionally rewrite/rerank, and return chunks with stage timings."""
    settings = get_settings()
    active_chunk_set = chunk_set if chunk_set is not None else settings.CHUNK_SET
    active_mode: str = mode if mode is not None else settings.RETRIEVAL_MODE
    active_reranker = reranker if reranker is not None else get_reranker(reranker_mode)
    reranker_active = not isinstance(active_reranker, NoopReranker)
    active_rewrite_mode: RewriteMode = (
        rewrite_mode if rewrite_mode is not None else settings.REWRITE
    )

    final_k = (
        top_k
        if top_k is not None
        else (settings.RERANK_TOP_K if reranker_active else settings.TOP_K)
    )
    if not question.strip() or final_k <= 0:
        return RetrievalResult(
            chunks=[],
            retrieval_ms=0.0,
            rerank_ms=0.0,
            reranker_active=reranker_active,
            rewrite_ms=0.0,
            standalone_question=question.strip(),
        )

    t_rw = time.perf_counter()
    rewrite_model: str | None = None
    if needs_rewrite(question, history=history, mode=active_rewrite_mode):
        active_rewriter = rewriter if rewriter is not None else QueryRewriter()
        rewrite_model = getattr(active_rewriter, "model", None)
        rw_res = await active_rewriter.rewrite(
            question,
            history=history,
            mode=active_rewrite_mode,
        )
    else:
        rw_res = RewriteResult(standalone_question=question.strip(), variants=[], used_llm=False)
    rewrite_ms = (time.perf_counter() - t_rw) * 1000.0
    if not rw_res.used_llm:
        rewrite_model = None

    queries = rw_res.all_queries() or [question.strip()]
    cand_limit = rerank_candidates if rerank_candidates is not None else settings.RERANK_CANDIDATES
    retrieval_k = max(cand_limit, final_k) if reranker_active else final_k
    fusion_k = rrf_k if rrf_k is not None else settings.RRF_K

    t_ret = time.perf_counter()
    per_query_lists: list[list[RetrievedChunk]] = []
    for query in queries:
        per_query_lists.append(
            await _retrieve_candidates(
                session,
                query,
                k=retrieval_k,
                active_mode=active_mode,
                candidate_pool=candidate_pool,
                rrf_k=rrf_k,
                embedder=embedder,
                chunk_set=active_chunk_set,
            )
        )
    if len(per_query_lists) == 1:
        candidates = per_query_lists[0]
        max_raw_score: float | None = None
    else:
        max_raw_score = max(
            (c.score for lst in per_query_lists for c in lst),
            default=None,
        )
        candidates = reciprocal_rank_fusion_many(
            per_query_lists,
            k=fusion_k,
            top_k=retrieval_k,
        )
    retrieval_ms = (time.perf_counter() - t_ret) * 1000.0

    if not reranker_active or not candidates:
        return RetrievalResult(
            chunks=candidates[:final_k],
            retrieval_ms=retrieval_ms,
            rerank_ms=0.0,
            reranker_active=reranker_active,
            rewrite_ms=rewrite_ms,
            standalone_question=rw_res.standalone_question,
            max_raw_score=max_raw_score,
            rewrite_used_llm=rw_res.used_llm,
            rewrite_input_tokens=rw_res.input_tokens,
            rewrite_output_tokens=rw_res.output_tokens,
            rewrite_total_tokens=rw_res.total_tokens,
            rewrite_model=rewrite_model,
        )

    t_rerank = time.perf_counter()
    reranked = await active_reranker.rerank(
        rw_res.standalone_question,
        candidates,
        top_k=final_k,
    )
    rerank_ms = (time.perf_counter() - t_rerank) * 1000.0
    rerank_usage = getattr(active_reranker, "last_usage", None)

    return RetrievalResult(
        chunks=reranked,
        retrieval_ms=retrieval_ms,
        rerank_ms=rerank_ms,
        reranker_active=True,
        rewrite_ms=rewrite_ms,
        standalone_question=rw_res.standalone_question,
        rewrite_used_llm=rw_res.used_llm,
        rewrite_input_tokens=rw_res.input_tokens,
        rewrite_output_tokens=rw_res.output_tokens,
        rewrite_total_tokens=rw_res.total_tokens,
        rewrite_model=rewrite_model,
        rerank_model=getattr(active_reranker, "model", None),
        rerank_input_tokens=getattr(rerank_usage, "input_tokens", None),
        rerank_output_tokens=getattr(rerank_usage, "output_tokens", None),
        rerank_total_tokens=getattr(rerank_usage, "total_tokens", None),
    )


async def retrieve_chunks(
    session: AsyncSession,
    question: str,
    *,
    top_k: int | None = None,
    mode: RetrievalMode | None = None,
    candidate_pool: int | None = None,
    rrf_k: int | None = None,
    embedder: GeminiEmbedder | None = None,
    reranker: Reranker | None = None,
    reranker_mode: RerankerMode | None = None,
    rerank_candidates: int | None = None,
    history: Sequence[HistoryTurn] | None = None,
    rewrite_mode: RewriteMode | None = None,
    rewriter: QueryRewriter | None = None,
    chunk_set: str | None = None,
) -> list[RetrievedChunk]:
    """Retrieve top_k chunks using the configured or specified RETRIEVAL_MODE and RERANKER."""
    result = await retrieve_and_rerank(
        session,
        question,
        top_k=top_k,
        mode=mode,
        candidate_pool=candidate_pool,
        rrf_k=rrf_k,
        embedder=embedder,
        reranker=reranker,
        reranker_mode=reranker_mode,
        rerank_candidates=rerank_candidates,
        history=history,
        rewrite_mode=rewrite_mode,
        rewriter=rewriter,
        chunk_set=chunk_set,
    )
    return result.chunks
