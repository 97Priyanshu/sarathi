"""Evaluation dataset schema, loader, and validator CLI."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, model_validator
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Document
from app.db.session import async_session_factory, engine

Language = Literal["hi", "en", "hinglish"]
DEFAULT_DATASET_PATH = Path("eval/questions.jsonl")


class HistoryTurn(BaseModel):
    """A single turn in optional conversation history."""

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class EvalQuestion(BaseModel):
    """Schema for one evaluation question record in questions.jsonl."""

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    language: Language
    answerable: bool
    gold_file_names: list[str] = Field(default_factory=list)
    gold_pages: list[int] = Field(default_factory=list)
    reference_answer: str = ""
    history: list[HistoryTurn] | None = None
    notes: str = ""

    @model_validator(mode="after")
    def _validate_gold_fields(self) -> EvalQuestion:
        if any(p < 1 for p in self.gold_pages):
            raise ValueError("gold_pages must contain positive 1-based page numbers")
        if self.answerable:
            if not self.gold_file_names:
                raise ValueError("answerable questions must specify at least one gold_file_name")
            if not self.gold_pages:
                raise ValueError("answerable questions must specify at least one gold_page")
        return self


@dataclass(frozen=True)
class ValidationReport:
    """Summary counts and DB verification results for an eval dataset."""

    total: int
    by_language: dict[str, int]
    answerable: int
    unanswerable: int
    missing_file_names: list[str]
    db_checked: bool


def load_questions(path: Path) -> list[EvalQuestion]:
    """Load and validate evaluation questions from a JSONL file."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    questions: list[EvalQuestion] = []
    seen_ids: set[str] = set()

    with path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc

            try:
                item = EvalQuestion.model_validate(data)
            except ValidationError as exc:
                raise ValueError(f"{path}:{line_no}: schema error: {exc}") from exc

            if item.id in seen_ids:
                raise ValueError(f"{path}:{line_no}: duplicate question id '{item.id}'")
            seen_ids.add(item.id)
            questions.append(item)

    return questions


async def find_missing_file_names(
    session: AsyncSession,
    questions: list[EvalQuestion],
) -> list[str]:
    """Return sorted gold_file_names that do not exist in the documents table."""
    referenced = {
        name.strip()
        for q in questions
        for name in q.gold_file_names
        if name.strip()
    }
    if not referenced:
        return []

    stmt = select(Document.file_name).where(Document.file_name.in_(referenced))
    existing = {row[0] for row in (await session.execute(stmt)).all()}
    return sorted(referenced - existing)


async def validate_dataset(
    path: Path,
    session: AsyncSession | None = None,
    check_db: bool = True,
) -> ValidationReport:
    """Validate dataset schema, compute summary counts, and optionally verify DB file names."""
    questions = load_questions(path)
    lang_counts = Counter(q.language for q in questions)
    answerable_count = sum(1 for q in questions if q.answerable)
    unanswerable_count = len(questions) - answerable_count

    missing_file_names: list[str] = []
    if check_db:
        if session is not None:
            missing_file_names = await find_missing_file_names(session, questions)
        else:
            async with async_session_factory() as db_session:
                missing_file_names = await find_missing_file_names(db_session, questions)

    return ValidationReport(
        total=len(questions),
        by_language={lang: lang_counts.get(lang, 0) for lang in ("hi", "en", "hinglish")},
        answerable=answerable_count,
        unanswerable=unanswerable_count,
        missing_file_names=missing_file_names,
        db_checked=check_db,
    )


def format_report(report: ValidationReport) -> str:
    """Format a ValidationReport as human-readable text."""
    lines = [
        f"Total questions: {report.total}",
        (
            "By language: "
            f"hi={report.by_language.get('hi', 0)}, "
            f"en={report.by_language.get('en', 0)}, "
            f"hinglish={report.by_language.get('hinglish', 0)}"
        ),
        f"Answerable: {report.answerable} | Unanswerable: {report.unanswerable}",
    ]
    if not report.db_checked:
        lines.append("DB check: skipped (--no-db)")
    elif report.missing_file_names:
        lines.append(
            f"Missing gold_file_names in documents table ({len(report.missing_file_names)}):"
        )
        for name in report.missing_file_names:
            lines.append(f"  - {name}")
    else:
        lines.append("DB check: all gold_file_names found in documents table.")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for the dataset validator."""
    parser = argparse.ArgumentParser(
        prog="python -m eval.schema",
        description="Validate an evaluation JSONL dataset against schema and documents table.",
    )
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to questions JSONL file (default: eval/questions.jsonl).",
    )
    parser.add_argument(
        "--no-db",
        action="store_true",
        help="Skip checking gold_file_names against the PostgreSQL documents table.",
    )
    return parser


async def _async_main(args: argparse.Namespace) -> int:
    try:
        report = await validate_dataset(args.path, check_db=not args.no_db)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Validation error: {exc}", file=sys.stderr)
        return 1
    finally:
        if not args.no_db:
            await engine.dispose()

    print(format_report(report))
    if report.missing_file_names:
        return 1
    return 0


def main() -> None:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_async_main(args)))


if __name__ == "__main__":
    main()
