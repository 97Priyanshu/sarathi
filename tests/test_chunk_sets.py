"""Tests for chunk_set support across CLI, store, and retrieval filters."""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.db.models import Chunk, ChunkSet
from app.ingest.chunk import PageChunk
from app.ingest.cli import build_parser as build_ingest_parser
from app.ingest.cli import ingest_pdfs
from app.ingest.store import DocumentMetadata, save_chunks, upsert_chunk_set, upsert_document
from app.retrieval.keyword import search_keyword
from app.retrieval.vector import search_chunks


def test_ingest_cli_accepts_chunk_set_flags() -> None:
    parser = build_ingest_parser()
    args = parser.parse_args(
        ["data/raw", "--chunk-size", "600", "--overlap", "100", "--chunk-set", "small_600"]
    )
    assert args.chunk_size == 600
    assert args.overlap == 100
    assert args.chunk_set == "small_600"


def test_ingest_cli_defaults() -> None:
    parser = build_ingest_parser()
    args = parser.parse_args(["data/raw"])
    assert args.chunk_size == 1200
    assert args.overlap == 150
    assert args.chunk_set == "default"


async def test_ingest_pdfs_validates_chunk_params(tmp_path: object) -> None:
    with pytest.raises(ValueError, match="chunk_size"):
        await ingest_pdfs(tmp_path, None, chunk_size=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="overlap"):
        await ingest_pdfs(tmp_path, None, chunk_size=500, overlap=500)  # type: ignore[arg-type]


async def test_upsert_chunk_set_executes_insert() -> None:
    session = AsyncMock()
    await upsert_chunk_set(session, name="small_600", chunk_size=600, overlap=100)
    assert session.execute.await_count == 1
    assert session.flush.await_count == 1
    assert ChunkSet.__tablename__ == "chunk_sets"


async def test_upsert_document_allows_new_chunk_set_for_existing_doc() -> None:
    existing_doc = SimpleNamespace(
        id=uuid.uuid4(),
        title="Old",
        scheme=None,
        language=None,
        source_url=None,
        source_date=None,
        file_name="old.pdf",
        page_count=1,
        status="indexed",
    )
    doc_result = MagicMock()
    doc_result.scalar_one_or_none.return_value = existing_doc

    has_chunks_result = MagicMock()
    has_chunks_result.scalar_one_or_none.return_value = None

    delete_result = MagicMock()
    session = AsyncMock()
    session.execute.side_effect = [doc_result, has_chunks_result, delete_result]

    meta = DocumentMetadata(
        title="New Title",
        file_name="new.pdf",
        file_hash="abc123",
        page_count=2,
    )
    doc, skipped = await upsert_document(session, meta, force=False, chunk_set="small_600")
    assert skipped is False
    assert doc is existing_doc
    assert session.execute.await_count == 3


async def test_upsert_document_skips_when_chunk_set_already_exists() -> None:
    existing_doc = SimpleNamespace(id=uuid.uuid4())
    doc_result = MagicMock()
    doc_result.scalar_one_or_none.return_value = existing_doc

    has_chunks_result = MagicMock()
    has_chunks_result.scalar_one_or_none.return_value = uuid.uuid4()

    session = AsyncMock()
    session.execute.side_effect = [doc_result, has_chunks_result]

    meta = DocumentMetadata(
        title="Title",
        file_name="file.pdf",
        file_hash="abc123",
        page_count=1,
    )
    doc, skipped = await upsert_document(session, meta, force=False, chunk_set="default")
    assert skipped is True
    assert doc is existing_doc


async def test_save_chunks_sets_chunk_set_field() -> None:
    session = AsyncMock()
    session.add_all = MagicMock()
    doc = SimpleNamespace(id=uuid.uuid4(), status="processing")
    chunks = [PageChunk(page=1, index=0, text="Sample scheme text.", language="en")]
    embeddings = [[0.1, 0.2]]

    count = await save_chunks(session, doc, chunks, embeddings, chunk_set="small_600")  # type: ignore[arg-type]
    assert count == 1
    added = session.add_all.call_args.args[0]
    assert isinstance(added[0], Chunk)
    assert added[0].chunk_set == "small_600"


async def test_vector_and_keyword_search_apply_chunk_set_filter() -> None:
    empty_res = MagicMock()
    empty_res.all.return_value = []
    session = AsyncMock()
    session.execute.return_value = empty_res

    await search_chunks(session, [0.1, 0.2], top_k=5, chunk_set="small_600")
    vec_stmt = session.execute.call_args_list[0].args[0]
    assert "chunks.chunk_set" in str(vec_stmt)

    await search_keyword(session, "ladli behna", top_k=5, chunk_set="small_600")
    kw_stmt = session.execute.call_args_list[1].args[0]
    assert "chunks.chunk_set" in str(kw_stmt)
