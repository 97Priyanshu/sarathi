"""Page-wise PDF text extraction with normalization and noise filtering."""

from __future__ import annotations

import logging
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pymupdf

logger = logging.getLogger(__name__)

MIN_PAGE_CHARS = 50
_HYPHEN_BREAK_RE = re.compile(
    r"([A-Za-z0-9\u0900-\u097F])-\s*\r?\n\s*([A-Za-z0-9\u0900-\u097F])"
)
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_MULTI_SPACE_RE = re.compile(r"[^\S\n]+")
_PAGE_NUM_RE = re.compile(r"^(?:page\s*)?\d+(?:\s*/\s*\d+|\s+of\s+\d+)?$", re.IGNORECASE)


@dataclass(frozen=True)
class ExtractedPage:
    """Cleaned text extracted from a single PDF page (1-indexed)."""

    page_number: int
    text: str


@dataclass(frozen=True)
class SkippedPage:
    """Record of a PDF page skipped during extraction."""

    page_number: int
    reason: str


@dataclass(frozen=True)
class ExtractionResult:
    """Result of extracting text from a PDF file."""

    file_path: Path
    page_count: int
    pages: list[ExtractedPage]
    skipped_pages: list[SkippedPage]


def normalize_text(text: str) -> str:
    """Normalize Unicode to NFC, fix line-break hyphenation, and tidy whitespace."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def _detect_repeated_edge_lines(
    page_lines: list[list[str]],
    min_pages_for_detection: int = 3,
) -> tuple[set[str], set[str]]:
    """Identify header and footer lines that repeat across >= 50% of pages."""
    num_pages = len(page_lines)
    if num_pages < min_pages_for_detection:
        return set(), set()

    threshold = max(3, (num_pages + 1) // 2)
    header_counts: Counter[str] = Counter()
    footer_counts: Counter[str] = Counter()

    for lines in page_lines:
        non_empty = [ln for ln in lines if ln]
        if not non_empty:
            continue
        for ln in non_empty[:2]:
            if len(ln) <= 120:
                header_counts[ln] += 1
        for ln in non_empty[-2:]:
            if len(ln) <= 120:
                footer_counts[ln] += 1

    headers = {ln for ln, cnt in header_counts.items() if cnt >= threshold}
    footers = {ln for ln, cnt in footer_counts.items() if cnt >= threshold}
    return headers, footers


def _strip_edge_lines(
    lines: list[str],
    repeated_headers: set[str],
    repeated_footers: set[str],
) -> str:
    """Remove repeated headers/footers and standalone page numbers from page edges."""
    if not lines:
        return ""

    start = 0
    end = len(lines)

    # Strip up to 2 leading non-empty lines if they are repeated headers or page numbers.
    checked = 0
    while start < end and checked < 2:
        ln = lines[start]
        if not ln:
            start += 1
            continue
        if ln in repeated_headers or _PAGE_NUM_RE.match(ln):
            start += 1
            checked += 1
        else:
            break

    # Strip up to 2 trailing non-empty lines if they are repeated footers or page numbers.
    checked = 0
    while end > start and checked < 2:
        ln = lines[end - 1]
        if not ln:
            end -= 1
            continue
        if ln in repeated_footers or _PAGE_NUM_RE.match(ln):
            end -= 1
            checked += 1
        else:
            break

    return _MULTI_NEWLINE_RE.sub("\n\n", "\n".join(lines[start:end])).strip()


def check_page_quality(text: str) -> str | None:
    """Return a skip reason if the page text is too short or gibberish, else None."""
    stripped = text.strip()
    if len(stripped) < MIN_PAGE_CHARS:
        return f"under_{MIN_PAGE_CHARS}_chars ({len(stripped)})"

    non_ws = [ch for ch in stripped if not ch.isspace()]
    if not non_ws:
        return f"under_{MIN_PAGE_CHARS}_chars (0)"

    total = len(non_ws)
    bad_encoding = 0
    odd_latin = 0
    recognizable = 0

    for ch in non_ws:
        code = ord(ch)
        if code == 0xFFFD or 0xE000 <= code <= 0xF8FF:
            bad_encoding += 1
        elif 0x0080 <= code <= 0x024F:
            odd_latin += 1
        elif ch.isalnum() or 0x0900 <= code <= 0x097F:
            recognizable += 1

    if bad_encoding / total > 0.05:
        return "gibberish_replacement_or_pua_chars"
    if odd_latin / total > 0.03:
        return "gibberish_legacy_font_encoding"
    if recognizable / total < 0.40:
        return "gibberish_low_alnum_ratio"

    return None


def extract_pdf(pdf_path: str | Path) -> ExtractionResult:
    """Extract cleaned, page-wise text from a PDF using PyMuPDF."""
    path = Path(pdf_path)
    doc = pymupdf.open(path)
    try:
        page_count = len(doc)
        raw_page_lines: list[list[str]] = []
        for page in doc:
            normalized = normalize_text(page.get_text("text"))
            raw_page_lines.append(normalized.split("\n") if normalized else [])
    finally:
        doc.close()

    repeated_headers, repeated_footers = _detect_repeated_edge_lines(raw_page_lines)

    extracted: list[ExtractedPage] = []
    skipped: list[SkippedPage] = []

    for idx, lines in enumerate(raw_page_lines, start=1):
        cleaned = _strip_edge_lines(lines, repeated_headers, repeated_footers)
        reason = check_page_quality(cleaned)
        if reason is not None:
            logger.info("Skipping %s page %d: %s", path.name, idx, reason)
            skipped.append(SkippedPage(page_number=idx, reason=reason))
            continue
        extracted.append(ExtractedPage(page_number=idx, text=cleaned))

    return ExtractionResult(
        file_path=path,
        page_count=page_count,
        pages=extracted,
        skipped_pages=skipped,
    )
