"""Unicode-aware tokenization for Hindi (Devanagari) and English full-text search.

Python's built-in ``\\w`` and PostgreSQL's default text-search parser split
Devanagari words at vowel signs (matras) and other combining marks because
those codepoints belong to Unicode category ``M`` (Mark). We use the ``regex``
package with ``[\\p{L}\\p{M}\\p{N}]+`` after NFC normalization so combining marks
stay attached to their base letters.

Limitation:
    Keyword matching operates on script tokens. A Hinglish (Latin-script)
    query such as ``"ladli behna yojana"`` will not keyword-match Devanagari
    text such as ``"लाड़ली बहना योजना"``; hybrid or vector mode is needed for
    cross-script retrieval.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Set as AbstractSet

import regex

# Keep Unicode Letters (L), Marks (M - Devanagari matras, virama, nukta, etc.),
# and Numbers (N). Whitespace and punctuation (including danda '।') are excluded.
_TOKEN_RE = regex.compile(r"[\p{L}\p{M}\p{N}]+")

_RAW_ENGLISH_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "he",
    "how",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "will",
    "with",
}

_RAW_HINDI_STOPWORDS = {
    "और",
    "एक",
    "कर",
    "कब",
    "कहाँ",
    "का",
    "कि",
    "की",
    "के",
    "को",
    "कैसे",
    "क्या",
    "था",
    "थी",
    "थे",
    "नहीं",
    "पर",
    "भी",
    "में",
    "यह",
    "या",
    "लिए",
    "वह",
    "से",
    "हैं",
    "है",
    "ही",
    "हो",
    "हों",
    "इस",
    "उस",
    "जो",
    "तो",
}

DEFAULT_STOPWORDS: frozenset[str] = frozenset(
    unicodedata.normalize("NFC", w).lower()
    for w in (_RAW_ENGLISH_STOPWORDS | _RAW_HINDI_STOPWORDS)
)


def tokenize(
    text: str,
    *,
    remove_stopwords: bool = True,
    stopwords: AbstractSet[str] | None = None,
) -> list[str]:
    """Normalize, lowercase, and split text into whole-word tokens.

    Preserves Devanagari combining marks (matras, halant, anusvara, nukta)
    while splitting on whitespace and punctuation (including the danda ``।``).
    """
    if not text:
        return []
    normalized = unicodedata.normalize("NFC", text).lower()
    tokens: list[str] = _TOKEN_RE.findall(normalized)
    if not remove_stopwords:
        return tokens
    stop = DEFAULT_STOPWORDS if stopwords is None else stopwords
    return [tok for tok in tokens if tok not in stop]


def tokenize_for_fts(
    text: str,
    *,
    remove_stopwords: bool = True,
    stopwords: AbstractSet[str] | None = None,
) -> str:
    """Return space-joined tokens suitable for PostgreSQL ``to_tsvector('simple', ...)``."""
    return " ".join(
        tokenize(text, remove_stopwords=remove_stopwords, stopwords=stopwords)
    )
