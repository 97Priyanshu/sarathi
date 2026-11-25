"""Chat API endpoints (streaming SSE and non-streaming) with citation checks and query logging."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Sequence

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.rate_limit import enforce_rate_limit
from app.db.models import QueryLog
from app.db.session import get_db
from app.ingest.embed import GeminiEmbedder
from app.llm.gemini import GeminiLLM
from app.llm.prompt import abstain_message, find_invalid_citations
from app.retrieval.vector import QUERY_TASK_TYPE, RetrievedChunk, retrieve_chunks, should_abstain

router = APIRouter(tags=["chat"])


class ChatRequest(BaseModel):
    """Request payload for /chat and /chat/stream."""

    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)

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


def get_embedder() -> GeminiEmbedder:
    """Provide a query-configured GeminiEmbedder instance."""
    return GeminiEmbedder(task_type=QUERY_TASK_TYPE)


def get_llm() -> GeminiLLM:
    """Provide a GeminiLLM instance."""
    return GeminiLLM()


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


async def _write_query_log(
    db: AsyncSession,
    *,
    question: str,
    answer: str | None,
    chunks: Sequence[RetrievedChunk],
    abstained: bool,
    retrieval_ms: float,
    llm_first_token_ms: float | None,
    total_ms: float,
) -> None:
    """Persist a QueryLog row with retrieval and LLM timing metrics."""
    top_score = max((chunk.score for chunk in chunks), default=None)
    log_row = QueryLog(
        question=question,
        answer=answer,
        retrieved_chunk_ids=[str(chunk.chunk_id) for chunk in chunks],
        top_score=top_score,
        abstained=abstained,
        latency_ms={
            "retrieval_ms": round(retrieval_ms, 2),
            "llm_first_token_ms": (
                round(llm_first_token_ms, 2) if llm_first_token_ms is not None else None
            ),
            "total_ms": round(total_ms, 2),
        },
    )
    db.add(log_row)
    await db.commit()


@router.post("/chat", response_model=ChatResponse, dependencies=[Depends(enforce_rate_limit)])
async def chat(
    payload: ChatRequest,
    db: AsyncSession = Depends(get_db),  # noqa: B008
    embedder: GeminiEmbedder = Depends(get_embedder),  # noqa: B008
    llm: GeminiLLM = Depends(get_llm),  # noqa: B008
) -> ChatResponse:
    """Answer a question synchronously with citations, abstaining if score < MIN_SCORE."""
    t_start = time.perf_counter()
    t_ret_start = t_start
    chunks = await retrieve_chunks(
        db,
        payload.question,
        top_k=payload.top_k,
        embedder=embedder,
    )
    retrieval_ms = (time.perf_counter() - t_ret_start) * 1000.0

    if should_abstain(chunks):
        answer = abstain_message(payload.question)
        total_ms = (time.perf_counter() - t_start) * 1000.0
        await _write_query_log(
            db,
            question=payload.question,
            answer=answer,
            chunks=chunks,
            abstained=True,
            retrieval_ms=retrieval_ms,
            llm_first_token_ms=None,
            total_ms=total_ms,
        )
        return ChatResponse(answer=answer, sources=[], abstained=True)

    sources = _to_source_items(chunks)
    llm_start = time.perf_counter()
    llm_first_token_ms: float | None = None
    parts: list[str] = []
    async for token in llm.stream_answer(payload.question, chunks):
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
    await _write_query_log(
        db,
        question=payload.question,
        answer=answer,
        chunks=chunks,
        abstained=False,
        retrieval_ms=retrieval_ms,
        llm_first_token_ms=llm_first_token_ms,
        total_ms=total_ms,
    )
    return ChatResponse(answer=answer, sources=sources, abstained=False)


@router.post("/chat/stream", dependencies=[Depends(enforce_rate_limit)])
async def chat_stream(
    payload: ChatRequest,
    db: AsyncSession = Depends(get_db),  # noqa: B008
    embedder: GeminiEmbedder = Depends(get_embedder),  # noqa: B008
    llm: GeminiLLM = Depends(get_llm),  # noqa: B008
) -> StreamingResponse:
    """Stream sources, answer tokens, and done/error events over Server-Sent Events."""

    async def event_stream() -> AsyncIterator[str]:
        t_start = time.perf_counter()
        try:
            t_ret_start = t_start
            chunks = await retrieve_chunks(
                db,
                payload.question,
                top_k=payload.top_k,
                embedder=embedder,
            )
            retrieval_ms = (time.perf_counter() - t_ret_start) * 1000.0

            if should_abstain(chunks):
                answer = abstain_message(payload.question)
                yield _format_sse("sources", {"sources": [], "abstained": True})
                yield _format_sse("token", {"token": answer})
                total_ms = (time.perf_counter() - t_start) * 1000.0
                await _write_query_log(
                    db,
                    question=payload.question,
                    answer=answer,
                    chunks=chunks,
                    abstained=True,
                    retrieval_ms=retrieval_ms,
                    llm_first_token_ms=None,
                    total_ms=total_ms,
                )
                yield _format_sse("done", {"abstained": True})
                return

            sources = _to_source_items(chunks)
            yield _format_sse(
                "sources",
                {"sources": [item.model_dump() for item in sources], "abstained": False},
            )

            llm_start = time.perf_counter()
            llm_first_token_ms: float | None = None
            parts: list[str] = []
            async for token in llm.stream_answer(payload.question, chunks):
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
            await _write_query_log(
                db,
                question=payload.question,
                answer=answer,
                chunks=chunks,
                abstained=False,
                retrieval_ms=retrieval_ms,
                llm_first_token_ms=llm_first_token_ms,
                total_ms=total_ms,
            )
            yield _format_sse("done", {"abstained": False})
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
