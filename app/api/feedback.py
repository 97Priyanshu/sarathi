"""Feedback API endpoint for thumbs up/down ratings on chat answers."""

from __future__ import annotations

import uuid
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Feedback, QueryLog
from app.db.session import get_db

router = APIRouter(tags=["feedback"])


class FeedbackRequest(BaseModel):
    """Request payload for POST /feedback."""

    query_log_id: uuid.UUID
    rating: Literal["up", "down"]
    comment: str | None = Field(default=None, max_length=2000)

    @field_validator("comment")
    @classmethod
    def _clean_comment(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class FeedbackResponse(BaseModel):
    """Response payload for POST /feedback."""

    id: str
    query_log_id: str
    rating: Literal["up", "down"]
    comment: str | None


@router.post("/feedback", response_model=FeedbackResponse, status_code=status.HTTP_201_CREATED)
async def submit_feedback(
    payload: FeedbackRequest,
    db: AsyncSession = Depends(get_db),  # noqa: B008
) -> FeedbackResponse:
    """Persist thumbs up/down feedback for an existing query log entry."""
    exists = (
        await db.execute(select(QueryLog.id).where(QueryLog.id == payload.query_log_id))
    ).scalar_one_or_none()
    if exists is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Query log not found",
        )

    feedback_id = uuid.uuid4()
    row = Feedback(
        id=feedback_id,
        query_log_id=payload.query_log_id,
        rating=payload.rating,
        comment=payload.comment,
    )
    db.add(row)
    await db.commit()

    return FeedbackResponse(
        id=str(feedback_id),
        query_log_id=str(payload.query_log_id),
        rating=payload.rating,
        comment=payload.comment,
    )
