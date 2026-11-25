"""Paragraph-aware, page-scoped text chunker with Devanagari support."""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.ingest.extract import ExtractedPage

DEFAULT_TARGET_CHARS = 1200
DEFAULT_OVERLAP_CHARS = 150

# Split on Devanagari danda (।) or ASCII period (.) followed by whitespace/end,
# without breaking decimal numbers like 1.5 or 2023.07.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=।)\s*|(?<!\d)\.(?=\s|$)")


@dataclass(frozen=True)
class PageChunk:
    """A single chunk scoped to one PDF page."""

    page: int
    index: int
    text: str
    language: str


def guess_language(text: str) -> str:
    """Guess whether text is Hindi ('hi'), English ('en'), or mixed ('hinglish')."""
    devanagari = 0
    latin = 0
    for ch in text:
        code = ord(ch)
        if 0x0900 <= code <= 0x097F and ch not in "।॥०१२३४५६७८९":
            devanagari += 1
        elif ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
            latin += 1

    total = devanagari + latin
    if total == 0:
        return "unknown"
    if devanagari / total >= 0.85:
        return "hi"
    if latin / total >= 0.85:
        return "en"
    return "hinglish"


def _split_sentences(paragraph: str) -> list[str]:
    """Split a paragraph on '।' and '.' while keeping punctuation attached."""
    parts: list[str] = []
    start = 0
    for match in _SENTENCE_SPLIT_RE.finditer(paragraph):
        end = match.end()
        # Include the '.' itself if matched by lookbehind-free pattern.
        segment = paragraph[start:end].strip()
        if segment:
            parts.append(segment)
        start = end
    tail = paragraph[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _split_long_unit(unit: str, max_chars: int) -> list[str]:
    """Split an oversized unit on whitespace boundaries, never mid-word."""
    words = unit.split()
    if not words:
        return []
    pieces: list[str] = []
    current: list[str] = []
    current_len = 0

    for word in words:
        added_len = len(word) + (1 if current else 0)
        if current and current_len + added_len > max_chars:
            pieces.append(" ".join(current))
            current = [word]
            current_len = len(word)
        else:
            current.append(word)
            current_len += added_len

    if current:
        pieces.append(" ".join(current))
    return pieces


def _to_atomic_units(text: str, target_chars: int) -> list[tuple[str, str]]:
    """Break page text into (unit_text, separator_before_next) pairs.

    Preserves paragraph boundaries where possible, falling back to sentence
    and word boundaries only when a unit exceeds target_chars.
    """
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text.strip()) if p.strip()]
    units: list[tuple[str, str]] = []

    for para in paragraphs:
        if len(para) <= target_chars:
            units.append((para, "\n\n"))
            continue

        sentences = _split_sentences(para)
        for sent_idx, sent in enumerate(sentences):
            sep = "\n\n" if sent_idx == len(sentences) - 1 else " "
            if len(sent) <= target_chars:
                units.append((sent, sep))
            else:
                pieces = _split_long_unit(sent, target_chars)
                for piece_idx, piece in enumerate(pieces):
                    piece_sep = sep if piece_idx == len(pieces) - 1 else " "
                    units.append((piece, piece_sep))

    return units


def _trailing_overlap(text: str, overlap_chars: int) -> str:
    """Return up to overlap_chars from the end of text without splitting a word."""
    if overlap_chars <= 0 or not text:
        return ""
    if len(text) <= overlap_chars:
        return text

    words = text.split()
    selected: list[str] = []
    total = 0
    for word in reversed(words):
        added = len(word) + (1 if selected else 0)
        if selected and total + added > overlap_chars:
            break
        selected.append(word)
        total += added
    selected.reverse()
    return " ".join(selected)


def chunk_page(
    page_number: int,
    text: str,
    target_chars: int = DEFAULT_TARGET_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
) -> list[PageChunk]:
    """Split a single page's text into overlapping, paragraph-aware chunks."""
    cleaned = text.strip()
    if not cleaned:
        return []

    units = _to_atomic_units(cleaned, target_chars)
    chunks: list[PageChunk] = []

    current_parts: list[str] = []
    current_seps: list[str] = []
    current_len = 0

    def _join_current() -> str:
        if not current_parts:
            return ""
        out = [current_parts[0]]
        for sep, part in zip(current_seps, current_parts[1:], strict=False):
            out.append(sep)
            out.append(part)
        return "".join(out)

    for unit_text, unit_sep in units:
        if not current_parts:
            current_parts = [unit_text]
            current_seps = []
            current_len = len(unit_text)
            continue

        sep_needed = current_seps[-1] if current_seps else unit_sep
        candidate_len = current_len + len(sep_needed) + len(unit_text)

        if candidate_len <= target_chars:
            current_parts.append(unit_text)
            current_seps.append(unit_sep)
            current_len = candidate_len
        else:
            chunk_text = _join_current()
            chunks.append(
                PageChunk(
                    page=page_number,
                    index=len(chunks),
                    text=chunk_text,
                    language=guess_language(chunk_text),
                )
            )
            overlap_text = _trailing_overlap(chunk_text, overlap_chars)
            if overlap_text and len(overlap_text) + 1 + len(unit_text) <= target_chars:
                current_parts = [overlap_text, unit_text]
                current_seps = [" ", unit_sep]
                current_len = len(overlap_text) + 1 + len(unit_text)
            else:
                current_parts = [unit_text]
                current_seps = []
                current_len = len(unit_text)

        # Keep track of the separator after the latest unit.
        if len(current_seps) < len(current_parts):
            current_seps.append(unit_sep)

    if current_parts:
        chunk_text = _join_current()
        chunks.append(
            PageChunk(
                page=page_number,
                index=len(chunks),
                text=chunk_text,
                language=guess_language(chunk_text),
            )
        )

    return chunks


def chunk_pages(
    pages: list[ExtractedPage],
    target_chars: int = DEFAULT_TARGET_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
) -> list[PageChunk]:
    """Chunk all extracted pages independently, never crossing page boundaries."""
    all_chunks: list[PageChunk] = []
    for page in pages:
        all_chunks.extend(
            chunk_page(
                page_number=page.page_number,
                text=page.text,
                target_chars=target_chars,
                overlap_chars=overlap_chars,
            )
        )
    return all_chunks
