"""Admin observability endpoints protected by ADMIN_TOKEN header."""

from __future__ import annotations

import hmac
import uuid
from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Query, status
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.models import Chunk, Document, Feedback, QueryLog
from app.db.session import get_db

router = APIRouter(prefix="/admin", tags=["admin"])


def require_admin_token(
    admin_token: str | None = Header(default=None, alias="ADMIN_TOKEN"),
) -> None:
    """Verify the ADMIN_TOKEN header against configured Settings.ADMIN_TOKEN."""
    expected = get_settings().ADMIN_TOKEN
    if not expected or not admin_token or not hmac.compare_digest(admin_token, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing ADMIN_TOKEN",
        )


class AdminStatsResponse(BaseModel):
    """Aggregate query, latency, token, cost, and feedback statistics."""

    total_queries: int
    abstained_count: int
    abstention_rate: float
    feedback_counts: dict[str, int]
    avg_latency_ms: dict[str, float | None]
    total_tokens: dict[str, int]
    total_estimated_cost_usd: float


class WeakAnswerChunk(BaseModel):
    """Retrieved chunk and score associated with a thumbs-down answer."""

    chunk_id: str
    title: str
    page: int
    text: str
    source_url: str | None
    score: float | None


class WeakAnswerItem(BaseModel):
    """A thumbs-down answer with its question, comment, and retrieved sources."""

    feedback_id: str
    query_log_id: str
    rating: str
    comment: str | None
    feedback_created_at: datetime
    question: str
    answer: str | None
    abstained: bool
    top_score: float | None
    chunks: list[WeakAnswerChunk]


class WeakAnswersResponse(BaseModel):
    """Response payload for GET /admin/weak-answers."""

    items: list[WeakAnswerItem]


def _avg_metric(rows: list[Any], key: str) -> float | None:
    vals = [
        float(row.latency_ms[key])
        for row in rows
        if isinstance(row.latency_ms, dict) and row.latency_ms.get(key) is not None
    ]
    if not vals:
        return None
    return round(sum(vals) / len(vals), 2)


@router.get(
    "/stats",
    response_model=AdminStatsResponse,
    dependencies=[Depends(require_admin_token)],
)
async def get_admin_stats(
    db: AsyncSession = Depends(get_db),  # noqa: B008
) -> AdminStatsResponse:
    """Return aggregate query counts, abstention rate, latencies, tokens, cost, and feedback."""
    query_rows = (
        await db.execute(
            select(
                QueryLog.abstained,
                QueryLog.latency_ms,
                QueryLog.token_counts,
                QueryLog.estimated_cost_usd,
            )
        )
    ).all()

    total_queries = len(query_rows)
    abstained_count = sum(1 for r in query_rows if r.abstained)
    abstention_rate = round(abstained_count / total_queries, 4) if total_queries else 0.0

    feedback_rows = (await db.execute(select(Feedback.rating))).scalars().all()
    up_count = sum(1 for r in feedback_rows if r == "up")
    down_count = sum(1 for r in feedback_rows if r == "down")

    avg_latency_ms = {
        key: _avg_metric(query_rows, key)
        for key in (
            "rewrite_ms",
            "retrieval_ms",
            "rerank_ms",
            "llm_first_token_ms",
            "total_ms",
        )
    }

    total_in = sum(
        int(r.token_counts.get("input_tokens") or 0)
        for r in query_rows
        if isinstance(r.token_counts, dict)
    )
    total_out = sum(
        int(r.token_counts.get("output_tokens") or 0)
        for r in query_rows
        if isinstance(r.token_counts, dict)
    )
    total_all = sum(
        int(r.token_counts.get("total_tokens") or 0)
        for r in query_rows
        if isinstance(r.token_counts, dict)
    )
    total_cost = round(
        sum(float(r.estimated_cost_usd) for r in query_rows if r.estimated_cost_usd is not None),
        8,
    )

    return AdminStatsResponse(
        total_queries=total_queries,
        abstained_count=abstained_count,
        abstention_rate=abstention_rate,
        feedback_counts={"up": up_count, "down": down_count},
        avg_latency_ms=avg_latency_ms,
        total_tokens={
            "input_tokens": total_in,
            "output_tokens": total_out,
            "total_tokens": total_all,
        },
        total_estimated_cost_usd=total_cost,
    )


@router.get(
    "/weak-answers",
    response_model=WeakAnswersResponse,
    dependencies=[Depends(require_admin_token)],
)
async def get_weak_answers(
    limit: int = Query(default=50, ge=1, le=200),
    db: AsyncSession = Depends(get_db),  # noqa: B008
) -> WeakAnswersResponse:
    """List thumbs-down answers with their question, retrieved chunks, and scores."""
    rows = (
        await db.execute(
            select(Feedback, QueryLog)
            .join(QueryLog, Feedback.query_log_id == QueryLog.id)
            .where(Feedback.rating == "down")
            .order_by(Feedback.created_at.desc())
            .limit(limit)
        )
    ).all()

    chunk_uuids: set[uuid.UUID] = set()
    for _, qlog in rows:
        for cid in qlog.retrieved_chunk_ids or []:
            try:
                chunk_uuids.add(uuid.UUID(str(cid)))
            except ValueError:
                continue

    chunk_map: dict[str, tuple[Chunk, Document]] = {}
    if chunk_uuids:
        chunk_rows = (
            await db.execute(
                select(Chunk, Document)
                .join(Document, Chunk.document_id == Document.id)
                .where(Chunk.id.in_(chunk_uuids))
            )
        ).all()
        chunk_map = {str(chunk.id): (chunk, doc) for chunk, doc in chunk_rows}

    items: list[WeakAnswerItem] = []
    for fb, qlog in rows:
        scores_map = qlog.retrieved_scores if isinstance(qlog.retrieved_scores, dict) else {}
        chunks_out: list[WeakAnswerChunk] = []
        for raw_cid in qlog.retrieved_chunk_ids or []:
            cid_str = str(raw_cid)
            pair = chunk_map.get(cid_str)
            if pair is None:
                continue
            chunk, doc = pair
            raw_score = scores_map.get(cid_str)
            score_val = float(raw_score) if raw_score is not None else None
            chunks_out.append(
                WeakAnswerChunk(
                    chunk_id=cid_str,
                    title=doc.title,
                    page=chunk.page_number,
                    text=chunk.text,
                    source_url=doc.source_url,
                    score=score_val,
                )
            )

        items.append(
            WeakAnswerItem(
                feedback_id=str(fb.id),
                query_log_id=str(qlog.id),
                rating=fb.rating,
                comment=fb.comment,
                feedback_created_at=fb.created_at,
                question=qlog.question,
                answer=qlog.answer,
                abstained=qlog.abstained,
                top_score=qlog.top_score,
                chunks=chunks_out,
            )
        )

    return WeakAnswersResponse(items=items)
