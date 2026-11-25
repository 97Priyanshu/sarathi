"""CLI entrypoint for ingesting PDFs into PostgreSQL + pgvector."""

from __future__ import annotations

import argparse
import asyncio
import csv
import logging
from datetime import date
from pathlib import Path

from app.db.session import async_session_factory, engine
from app.ingest.chunk import chunk_pages
from app.ingest.embed import GeminiEmbedder
from app.ingest.extract import extract_pdf
from app.ingest.store import DocumentMetadata, compute_file_hash, save_chunks, upsert_document

logger = logging.getLogger(__name__)


def _parse_date(raw: str | None) -> date | None:
    """Parse YYYY-MM-DD or YYYY-MM date strings from sources.csv."""
    if not raw:
        return None
    val = raw.strip()
    if not val:
        return None
    if len(val) == 7 and val[4] == "-":
        val = f"{val}-01"
    try:
        return date.fromisoformat(val)
    except ValueError:
        return None


def load_sources_csv(sources_path: Path | None) -> dict[str, dict[str, str]]:
    """Load sources.csv keyed by normalized relative path."""
    if sources_path is None or not sources_path.is_file():
        return {}
    with sources_path.open("r", encoding="utf-8", newline="") as f:
        return {
            row["file_name"].replace("\\", "/"): row
            for row in csv.DictReader(f)
            if row.get("file_name")
        }


def discover_pdfs(target: Path) -> list[Path]:
    """Return sorted list of PDFs from a file or directory."""
    if target.is_file():
        return [target] if target.suffix.lower() == ".pdf" else []
    if target.is_dir():
        return sorted(target.rglob("*.pdf"))
    raise FileNotFoundError(f"Input path does not exist: {target}")


async def ingest_pdfs(
    input_path: Path,
    sources_path: Path | None,
    force: bool = False,
) -> None:
    """Run extraction, chunking, embedding, and DB persistence for PDFs."""
    sources = load_sources_csv(sources_path)
    pdfs = discover_pdfs(input_path)
    if not pdfs:
        print(f"No PDF files found at {input_path}")
        return

    embedder = GeminiEmbedder()

    for pdf_path in pdfs:
        rel_path = pdf_path.as_posix()
        row = sources.get(rel_path) or sources.get(pdf_path.name, {})
        file_hash = compute_file_hash(pdf_path)

        async with async_session_factory() as session:
            extraction = extract_pdf(pdf_path)
            meta = DocumentMetadata(
                title=(row.get("title") or pdf_path.stem).strip(),
                scheme=(row.get("scheme") or "").strip() or None,
                language=(row.get("language") or "").strip() or None,
                source_url=(row.get("source_url") or "").strip() or None,
                source_date=_parse_date(row.get("source_date")),
                file_name=rel_path,
                file_hash=file_hash,
                page_count=extraction.page_count,
            )

            doc, skipped_doc = await upsert_document(session, meta, force=force)
            if skipped_doc:
                await session.rollback()
                print(
                    f"{rel_path}: skipped (already indexed) | "
                    f"pages={extraction.page_count} chunks=0 "
                    f"skipped_pages={len(extraction.skipped_pages)} "
                    f"embeddings_new=0 embeddings_reused=0"
                )
                continue

            chunks = chunk_pages(extraction.pages)
            embed_result = await embedder.embed_texts(
                session,
                [c.text for c in chunks],
            )
            inserted = await save_chunks(session, doc, chunks, embed_result.vectors)
            print(
                f"{rel_path}: indexed | "
                f"pages={extraction.page_count} chunks={inserted} "
                f"skipped_pages={len(extraction.skipped_pages)} "
                f"embeddings_new={embed_result.new_count} "
                f"embeddings_reused={embed_result.reused_count}"
            )


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m app.ingest.cli",
        description="Ingest PDF documents into Sarathi PostgreSQL + pgvector.",
    )
    parser.add_argument(
        "input_path",
        type=Path,
        help="Path to a PDF file or directory containing PDFs (e.g., data/raw).",
    )
    parser.add_argument(
        "--sources",
        type=Path,
        default=None,
        help="Path to sources.csv metadata file (e.g., data/sources.csv).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-ingest and replace chunks for documents already in the database.",
    )
    return parser


async def _async_main(args: argparse.Namespace) -> None:
    try:
        await ingest_pdfs(
            input_path=args.input_path,
            sources_path=args.sources,
            force=args.force,
        )
    finally:
        await engine.dispose()


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    parser = build_parser()
    args = parser.parse_args()
    asyncio.run(_async_main(args))


if __name__ == "__main__":
    main()
