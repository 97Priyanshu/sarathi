"""Chat API endpoints (streaming SSE and non-streaming) with citation checks and query logging."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator, Sequence

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.observability import build_token_counts, estimate_cost_usd
from app.core.rate_limit import enforce_rate_limit
from app.db.models import QueryLog
from app.db.session import get_db
from app.ingest.embed import GeminiEmbedder
from app.llm.gemini import GeminiLLM
from app.llm.prompt import abstain_message, find_invalid_citations
from app.retrieval.rerank import Reranker
from app.retrieval.rerank import get_reranker as build_reranker
from app.retrieval.rewrite import HistoryTurn, QueryRewriter
from app.retrieval.search import (
    QUERY_TASK_TYPE,
    RetrievedChunk,
    retrieve_and_rerank,
    should_abstain,
)

router = APIRouter(tags=["chat"])


class ChatRequest(BaseModel):
    """Request payload for /chat and /chat/stream."""

    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    history: list[HistoryTurn] = Field(default_factory=list)

    @field_validator("question")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question must not be blank")
        return cleaned


class SourceItem(BaseModel):
    """Citation metadata for a retrieved source chunk."""

    index: int
    chunk_id: str
    title: str
    page: int
    passage: str
    source_url: str | None
    score: float


class ChatResponse(BaseModel):
    """Non-streaming response payload for /chat."""

    answer: str
    sources: list[SourceItem]
    abstained: bool
    query_log_id: str


def get_embedder() -> GeminiEmbedder:
    """Provide a query-configured GeminiEmbedder instance."""
    return GeminiEmbedder(task_type=QUERY_TASK_TYPE)


def get_llm() -> GeminiLLM:
    """Provide a GeminiLLM instance."""
    return GeminiLLM()


def get_reranker() -> Reranker:
    """Provide the configured Reranker backend."""
    return build_reranker()


def get_rewriter() -> QueryRewriter | None:
    """Provide an optional QueryRewriter override (lazy-built when None)."""
    return None


def _to_source_items(chunks: Sequence[RetrievedChunk]) -> list[SourceItem]:
    """Convert retrieved chunks into 1-indexed citation metadata items."""
    return [
        SourceItem(
            index=idx,
            chunk_id=str(chunk.chunk_id),
            title=chunk.title,
            page=chunk.page,
            passage=chunk.text,
            source_url=chunk.source_url,
            score=round(chunk.score, 6),
        )
        for idx, chunk in enumerate(chunks, start=1)
    ]


def _format_sse(event: str, data: dict[str, object]) -> str:
    """Format a Server-Sent Event frame."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _build_observability_fields(
    ret: object,
    embedder: GeminiEmbedder,
    llm: GeminiLLM,
    *,
    abstained: bool,
) -> tuple[dict[str, str | None], dict[str, object], float | None]:
    """Assemble model names, token counts, and estimated USD cost for query logging."""
    settings = get_settings()
    embed_model = getattr(embedder, "model", None) or settings.EMBEDDING_MODEL
    llm_model = (getattr(llm, "model", None) or settings.LLM_MODEL) if not abstained else None
    models: dict[str, str | None] = {
        "embedding": embed_model if settings.RETRIEVAL_MODE in ("vector", "hybrid") else None,
        "rewrite": getattr(ret, "rewrite_model", None),
        "rerank": getattr(ret, "rerank_model", None),
        "llm": llm_model,
    }

    llm_usage = getattr(llm, "last_usage", None) if not abstained else None
    token_counts = build_token_counts(
        llm_tokens=(
            getattr(llm_usage, "input_tokens", None),
            getattr(llm_usage, "output_tokens", None),
            getattr(llm_usage, "total_tokens", None),
        ),
        rewrite_tokens=(
            getattr(ret, "rewrite_input_tokens", None),
            getattr(ret, "rewrite_output_tokens", None),
            getattr(ret, "rewrite_total_tokens", None),
        ),
        rerank_tokens=(
            getattr(ret, "rerank_input_tokens", None),
            getattr(ret, "rerank_output_tokens", None),
            getattr(ret, "rerank_total_tokens", None),
        ),
    )

    if token_counts:
        cost = estimate_cost_usd(
            token_counts.get("input_tokens"),
            token_counts.get("output_tokens"),
            settings=settings,
        )
    elif abstained:
        cost = 0.0
    else:
        cost = None
    return models, token_counts, cost


async def _write_query_log(
    db: AsyncSession,
    *,
    question: str,
    answer: str | None,
    chunks: Sequence[RetrievedChunk],
    abstained: bool,
    rewrite_ms: float,
    retrieval_ms: float,
    rerank_ms: float,
    llm_first_token_ms: float | None,
    total_ms: float,
    models: dict[str, str | None],
    token_counts: dict[str, object],
    estimated_cost_usd: float | None,
) -> uuid.UUID:
    """Persist a QueryLog row with per-stage timing, model, token, and cost metrics."""
    log_id = uuid.uuid4()
    top_score = max((chunk.score for chunk in chunks), default=None)
    log_row = QueryLog(
        id=log_id,
        question=question,
        answer=answer,
        retrieved_chunk_ids=[str(chunk.chunk_id) for chunk in chunks],
        retrieved_scores={str(chunk.chunk_id): round(chunk.score, 6) for chunk in chunks},
        top_score=top_score,
        abstained=abstained,
        latency_ms={
            "rewrite_ms": round(rewrite_ms, 2),
            "retrieval_ms": round(retrieval_ms, 2),
            "rerank_ms": round(rerank_ms, 2),
            "llm_first_token_ms": (
                round(llm_first_token_ms, 2) if llm_first_token_ms is not None else None
            ),
            "total_ms": round(total_ms, 2),
        },
        models=models,
        token_counts=token_counts,
        estimated_cost_usd=estimated_cost_usd,
    )
    db.add(log_row)
    await db.commit()
    return log_id


@router.post("/chat", response_model=ChatResponse, dependencies=[Depends(enforce_rate_limit)])
async def chat(
    payload: ChatRequest,
    db: AsyncSession = Depends(get_db),  # noqa: B008
    embedder: GeminiEmbedder = Depends(get_embedder),  # noqa: B008
    llm: GeminiLLM = Depends(get_llm),  # noqa: B008
    reranker: Reranker = Depends(get_reranker),  # noqa: B008
    rewriter: QueryRewriter | None = Depends(get_rewriter),  # noqa: B008
) -> ChatResponse:
    """Answer a question synchronously with citations, abstaining if score < threshold."""
    t_start = time.perf_counter()
    history = payload.history[-6:]
    ret = await retrieve_and_rerank(
        db,
        payload.question,
        top_k=payload.top_k,
        embedder=embedder,
        reranker=reranker,
        history=history,
        rewriter=rewriter,
    )
    chunks = ret.chunks
    rewrite_ms = ret.rewrite_ms
    retrieval_ms = ret.retrieval_ms
    rerank_ms = ret.rerank_ms
    answer_question = ret.standalone_question or payload.question

    if should_abstain(
        chunks,
        reranker_active=ret.reranker_active,
        score_override=ret.max_raw_score,
    ):
        answer = abstain_message(payload.question)
        total_ms = (time.perf_counter() - t_start) * 1000.0
        models, token_counts, cost = _build_observability_fields(
            ret, embedder, llm, abstained=True
        )
        log_id = await _write_query_log(
            db,
            question=payload.question,
            answer=answer,
            chunks=chunks,
            abstained=True,
            rewrite_ms=rewrite_ms,
            retrieval_ms=retrieval_ms,
            rerank_ms=rerank_ms,
            llm_first_token_ms=None,
            total_ms=total_ms,
            models=models,
            token_counts=token_counts,
            estimated_cost_usd=cost,
        )
        return ChatResponse(
            answer=answer,
            sources=[],
            abstained=True,
            query_log_id=str(log_id),
        )

    sources = _to_source_items(chunks)
    llm_start = time.perf_counter()
    llm_first_token_ms: float | None = None
    parts: list[str] = []
    async for token in llm.stream_answer(answer_question, chunks):
        if llm_first_token_ms is None:
            llm_first_token_ms = (time.perf_counter() - llm_start) * 1000.0
        parts.append(token)

    answer = "".join(parts)
    invalid = find_invalid_citations(answer, len(sources))
    if invalid:
        raise HTTPException(
            status_code=502,
            detail=f"Model produced invalid citations: {invalid}",
        )

    total_ms = (time.perf_counter() - t_start) * 1000.0
    models, token_counts, cost = _build_observability_fields(
        ret, embedder, llm, abstained=False
    )
    log_id = await _write_query_log(
        db,
        question=payload.question,
        answer=answer,
        chunks=chunks,
        abstained=False,
        rewrite_ms=rewrite_ms,
        retrieval_ms=retrieval_ms,
        rerank_ms=rerank_ms,
        llm_first_token_ms=llm_first_token_ms,
        total_ms=total_ms,
        models=models,
        token_counts=token_counts,
        estimated_cost_usd=cost,
    )
    return ChatResponse(
        answer=answer,
        sources=sources,
        abstained=False,
        query_log_id=str(log_id),
    )


@router.post("/chat/stream", dependencies=[Depends(enforce_rate_limit)])
async def chat_stream(
    payload: ChatRequest,
    db: AsyncSession = Depends(get_db),  # noqa: B008
    embedder: GeminiEmbedder = Depends(get_embedder),  # noqa: B008
    llm: GeminiLLM = Depends(get_llm),  # noqa: B008
    reranker: Reranker = Depends(get_reranker),  # noqa: B008
    rewriter: QueryRewriter | None = Depends(get_rewriter),  # noqa: B008
) -> StreamingResponse:
    """Stream sources, answer tokens, and done/error events over Server-Sent Events."""

    async def event_stream() -> AsyncIterator[str]:
        t_start = time.perf_counter()
        try:
            history = payload.history[-6:]
            ret = await retrieve_and_rerank(
                db,
                payload.question,
                top_k=payload.top_k,
                embedder=embedder,
                reranker=reranker,
                history=history,
                rewriter=rewriter,
            )
            chunks = ret.chunks
            rewrite_ms = ret.rewrite_ms
            retrieval_ms = ret.retrieval_ms
            rerank_ms = ret.rerank_ms
            answer_question = ret.standalone_question or payload.question

            if should_abstain(
                chunks,
                reranker_active=ret.reranker_active,
                score_override=ret.max_raw_score,
            ):
                answer = abstain_message(payload.question)
                yield _format_sse("sources", {"sources": [], "abstained": True})
                yield _format_sse("token", {"token": answer})
                total_ms = (time.perf_counter() - t_start) * 1000.0
                models, token_counts, cost = _build_observability_fields(
                    ret, embedder, llm, abstained=True
                )
                log_id = await _write_query_log(
                    db,
                    question=payload.question,
                    answer=answer,
                    chunks=chunks,
                    abstained=True,
                    rewrite_ms=rewrite_ms,
                    retrieval_ms=retrieval_ms,
                    rerank_ms=rerank_ms,
                    llm_first_token_ms=None,
                    total_ms=total_ms,
                    models=models,
                    token_counts=token_counts,
                    estimated_cost_usd=cost,
                )
                yield _format_sse("done", {"abstained": True, "query_log_id": str(log_id)})
                return

            sources = _to_source_items(chunks)
            yield _format_sse(
                "sources",
                {"sources": [item.model_dump() for item in sources], "abstained": False},
            )

            llm_start = time.perf_counter()
            llm_first_token_ms: float | None = None
            parts: list[str] = []
            async for token in llm.stream_answer(answer_question, chunks):
                if llm_first_token_ms is None:
                    llm_first_token_ms = (time.perf_counter() - llm_start) * 1000.0
                parts.append(token)
                yield _format_sse("token", {"token": token})

            answer = "".join(parts)
            invalid = find_invalid_citations(answer, len(sources))
            if invalid:
                yield _format_sse(
                    "error",
                    {"detail": f"Model produced invalid citations: {invalid}"},
                )
                return

            total_ms = (time.perf_counter() - t_start) * 1000.0
            models, token_counts, cost = _build_observability_fields(
                ret, embedder, llm, abstained=False
            )
            log_id = await _write_query_log(
                db,
                question=payload.question,
                answer=answer,
                chunks=chunks,
                abstained=False,
                rewrite_ms=rewrite_ms,
                retrieval_ms=retrieval_ms,
                rerank_ms=rerank_ms,
                llm_first_token_ms=llm_first_token_ms,
                total_ms=total_ms,
                models=models,
                token_counts=token_counts,
                estimated_cost_usd=cost,
            )
            yield _format_sse("done", {"abstained": False, "query_log_id": str(log_id)})
        except Exception as exc:
            yield _format_sse("error", {"detail": str(exc)})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
