"""Reciprocal Rank Fusion (RRF) for combining ranked candidate lists."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import replace

from app.retrieval.vector import RetrievedChunk


def reciprocal_rank_fusion_many(
    result_lists: Sequence[Sequence[RetrievedChunk]],
    *,
    k: int = 60,
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    """Fuse multiple ranked candidate lists using Reciprocal Rank Fusion.

    Each candidate receives ``1 / (k + rank)`` (1-indexed) from each list it
    appears in. Ties preserve first-seen order across lists.
    """
    if k < 0:
        raise ValueError(f"RRF constant k must be non-negative, got {k}")
    if top_k is not None and top_k <= 0:
        return []

    scores: dict[uuid.UUID, float] = {}
    chunks_by_id: dict[uuid.UUID, RetrievedChunk] = {}
    first_seen: dict[uuid.UUID, int] = {}

    for results in result_lists:
        for rank, chunk in enumerate(results, start=1):
            cid = chunk.chunk_id
            if cid not in chunks_by_id:
                chunks_by_id[cid] = chunk
                first_seen[cid] = len(first_seen)
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)

    fused = [
        replace(chunks_by_id[cid], score=score)
        for cid, score in scores.items()
    ]
    fused.sort(key=lambda c: (-c.score, first_seen[c.chunk_id]))

    if top_k is not None:
        return fused[:top_k]
    return fused


def reciprocal_rank_fusion(
    vector_results: Sequence[RetrievedChunk],
    keyword_results: Sequence[RetrievedChunk],
    *,
    k: int = 60,
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    """Fuse vector and keyword ranked lists using Reciprocal Rank Fusion."""
    return reciprocal_rank_fusion_many(
        [vector_results, keyword_results],
        k=k,
        top_k=top_k,
    )
