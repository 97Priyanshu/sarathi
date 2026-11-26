"""Sample chunks across documents and ask Gemini to draft evaluation questions."""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import uuid
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from google import genai
from google.genai import types
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.models import Chunk, Document
from app.db.session import async_session_factory, engine
from eval.schema import Language

LANGUAGES: tuple[Language, ...] = ("hi", "en", "hinglish")
DEFAULT_OUTPUT_PATH = Path("eval/drafts.jsonl")


@dataclass(frozen=True)
class SampledChunk:
    """A document chunk selected for drafting an evaluation question."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    file_name: str
    title: str
    scheme: str | None
    page_number: int
    text: str


def sample_chunks_across_documents(
    chunks: Sequence[SampledChunk],
    count: int,
    seed: int = 42,
) -> list[SampledChunk]:
    """Sample up to `count` chunks spread evenly across documents via round-robin."""
    if count <= 0 or not chunks:
        return []

    rng = random.Random(seed)
    by_doc: dict[uuid.UUID, list[SampledChunk]] = defaultdict(list)
    for chunk in chunks:
        by_doc[chunk.document_id].append(chunk)

    doc_ids = list(by_doc.keys())
    rng.shuffle(doc_ids)
    for doc_id in doc_ids:
        rng.shuffle(by_doc[doc_id])

    selected: list[SampledChunk] = []
    while len(selected) < count:
        added_in_round = False
        for doc_id in doc_ids:
            if by_doc[doc_id]:
                selected.append(by_doc[doc_id].pop())
                added_in_round = True
                if len(selected) >= count:
                    break
        if not added_in_round:
            break
    return selected


def build_draft_prompt(chunk: SampledChunk, target_language: Language) -> str:
    """Build the Gemini prompt requesting a paraphrased draft question with page number."""
    lang_instruction = {
        "hi": "Write the question and reference_answer in natural Hindi (Devanagari script).",
        "en": "Write the question and reference_answer in natural English.",
        "hinglish": (
            "Write the question and reference_answer in natural Hinglish "
            "(conversational Hindi-English mix in Roman script, e.g., "
            "'Ladli Behna yojana me kitne paise milte hain?')."
        ),
    }[target_language]

    return (
        "You are helping build an evaluation dataset for Sarathi, a citizen assistant "
        "for Madhya Pradesh and central government schemes.\n\n"
        f"Source document: {chunk.title}\n"
        f"File name: {chunk.file_name}\n"
        f"Page number: {chunk.page_number}\n"
        f"Target language: {target_language}\n\n"
        "Passage:\n"
        f'"""\n{chunk.text}\n"""\n\n'
        "Instructions:\n"
        "1. Draft ONE realistic question a citizen would ask that is clearly answered by "
        "this passage.\n"
        "2. You MUST paraphrase: do NOT copy the exact sentence wording or phrasing from "
        "the passage.\n"
        f"3. {lang_instruction}\n"
        f"4. Include the page number ({chunk.page_number}) in your JSON output.\n"
        "5. Provide a concise reference_answer grounded strictly in the passage.\n\n"
        "Return a JSON object with exactly these keys:\n"
        '{"question": "...", "reference_answer": "...", '
        f'"page_number": {chunk.page_number}, "notes": "short verification note"}}'
    )


def _parse_draft_response(raw_text: str, chunk: SampledChunk) -> dict[str, object]:
    """Parse Gemini JSON response with safe fallbacks."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:]).strip()
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("Expected JSON object from Gemini")
    question = str(data.get("question", "")).strip()
    reference_answer = str(data.get("reference_answer", "")).strip()
    page_number = int(data.get("page_number", chunk.page_number))
    notes = str(data.get("notes", "")).strip()
    if not question:
        raise ValueError("Gemini returned an empty question")
    return {
        "question": question,
        "reference_answer": reference_answer,
        "page_number": page_number,
        "notes": notes,
    }


async def fetch_candidate_chunks(
    session: AsyncSession,
    min_chars: int = 120,
) -> list[SampledChunk]:
    """Fetch candidate chunks joined with document metadata from PostgreSQL."""
    stmt = (
        select(
            Chunk.id,
            Chunk.document_id,
            Document.file_name,
            Document.title,
            Document.scheme,
            Chunk.page_number,
            Chunk.text,
        )
        .join(Document, Chunk.document_id == Document.id)
        .where(Chunk.char_count >= min_chars)
    )
    rows = (await session.execute(stmt)).all()
    return [
        SampledChunk(
            chunk_id=row.id,
            document_id=row.document_id,
            file_name=row.file_name,
            title=row.title,
            scheme=row.scheme,
            page_number=row.page_number,
            text=row.text,
        )
        for row in rows
    ]


async def draft_questions_for_chunks(
    chunks: Sequence[SampledChunk],
    client: genai.Client,
    model: str,
) -> list[dict[str, object]]:
    """Call Gemini to draft one paraphrased question per sampled chunk."""
    drafts: list[dict[str, object]] = []
    for idx, chunk in enumerate(chunks, start=1):
        language = LANGUAGES[(idx - 1) % len(LANGUAGES)]
        prompt = build_draft_prompt(chunk, language)
        response = await asyncio.to_thread(
            client.models.generate_content,
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.4,
                response_mime_type="application/json",
            ),
        )
        parsed = _parse_draft_response(response.text or "", chunk)
        page_num = int(parsed["page_number"])
        note_detail = str(parsed["notes"])
        drafts.append(
            {
                "id": f"draft_{idx:03d}",
                "question": parsed["question"],
                "language": language,
                "answerable": True,
                "gold_file_names": [chunk.file_name],
                "gold_pages": [page_num],
                "reference_answer": parsed["reference_answer"],
                "history": None,
                "notes": (
                    f"DRAFT (page {page_num}, {chunk.title})"
                    + (f": {note_detail}" if note_detail else "")
                ),
            }
        )
    return drafts


def write_drafts_jsonl(drafts: Sequence[dict[str, object]], output_path: Path) -> None:
    """Write drafted questions to a JSONL file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for item in drafts:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for drafting eval questions."""
    parser = argparse.ArgumentParser(
        prog="python -m scripts.draft_eval_questions",
        description="Sample DB chunks across documents and draft eval questions via Gemini.",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=20,
        help="Number of draft questions to generate (default: 20).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output JSONL path (default: eval/drafts.jsonl).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for chunk sampling (default: 42).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Gemini model override (default: LLM_MODEL from settings).",
    )
    return parser


async def _async_main(args: argparse.Namespace) -> int:
    settings = get_settings()
    model = args.model or settings.LLM_MODEL
    client = genai.Client(api_key=settings.GEMINI_API_KEY)

    try:
        async with async_session_factory() as session:
            candidates = await fetch_candidate_chunks(session)
        sampled = sample_chunks_across_documents(candidates, count=args.count, seed=args.seed)
        if not sampled:
            print("No eligible chunks found in the database.")
            return 1
        drafts = await draft_questions_for_chunks(sampled, client=client, model=model)
        write_drafts_jsonl(drafts, args.output)
        print(f"Wrote {len(drafts)} draft questions to {args.output}")
        return 0
    finally:
        await engine.dispose()


def main() -> None:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_async_main(args)))


if __name__ == "__main__":
    main()
