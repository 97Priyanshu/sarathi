"""Tests for Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import uuid

import pytest

from app.retrieval.fusion import reciprocal_rank_fusion, reciprocal_rank_fusion_many
from app.retrieval.vector import RetrievedChunk


def _chunk(cid: uuid.UUID, score: float = 0.0, text: str = "t") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        document_id=uuid.uuid4(),
        text=text,
        title="Doc",
        page=1,
        source_url=None,
        score=score,
        file_name="doc.pdf",
    )


def test_rrf_combines_ranks_with_k60() -> None:
    """Chunks appearing in both lists rank higher than single-list chunks."""
    c_both = uuid.uuid4()
    c_vec_only = uuid.uuid4()
    c_kw_only = uuid.uuid4()

    vec = [_chunk(c_vec_only, 0.9), _chunk(c_both, 0.8)]
    kw = [_chunk(c_both, 0.5), _chunk(c_kw_only, 0.3)]

    fused = reciprocal_rank_fusion(vec, kw, k=60)
    assert [c.chunk_id for c in fused] == [c_both, c_vec_only, c_kw_only]
    assert fused[0].score == pytest.approx(1.0 / 62 + 1.0 / 61)
    assert fused[1].score == pytest.approx(1.0 / 61)
    assert fused[2].score == pytest.approx(1.0 / 62)


def test_rrf_respects_top_k_and_empty_inputs() -> None:
    """top_k truncates output and empty inputs return empty list."""
    assert reciprocal_rank_fusion([], [], k=60) == []

    ids = [uuid.uuid4() for _ in range(4)]
    vec = [_chunk(cid) for cid in ids]
    fused = reciprocal_rank_fusion(vec, [], k=60, top_k=2)
    assert [c.chunk_id for c in fused] == ids[:2]


def test_rrf_many_merges_three_query_variant_lists() -> None:
    """reciprocal_rank_fusion_many merges 3+ lists and boosts consensus chunks."""
    c_all = uuid.uuid4()
    c_two = uuid.uuid4()
    c_one = uuid.uuid4()

    l1 = [_chunk(c_one), _chunk(c_all)]
    l2 = [_chunk(c_all), _chunk(c_two)]
    l3 = [_chunk(c_two), _chunk(c_all)]

    fused = reciprocal_rank_fusion_many([l1, l2, l3], k=60)
    assert fused[0].chunk_id == c_all
    assert fused[0].score == pytest.approx(1.0 / 62 + 1.0 / 61 + 1.0 / 62)
