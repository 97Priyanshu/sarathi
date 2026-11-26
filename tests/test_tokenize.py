"""Tests for Unicode-aware Hindi and English tokenization."""

from __future__ import annotations

import unicodedata

from app.retrieval.tokenize import tokenize, tokenize_for_fts


def test_devanagari_matras_stay_attached() -> None:
    """Devanagari vowel signs (matras) and nukta must not split words."""
    tokens = tokenize("लाड़ली बहना योजना")
    assert tokens == ["लाड़ली", "बहना", "योजना"]
    assert len(tokens) == 3


def test_punctuation_and_danda_split_tokens() -> None:
    """Whitespace, English punctuation, and Hindi danda '।' split tokens cleanly."""
    text = "पात्रता: महिला की आयु 21-60 वर्ष होनी चाहिए। अधिक जानकारी, पोर्टल पर देखें॥"
    tokens = tokenize(text, remove_stopwords=False)
    assert "चाहिए" in tokens
    assert "।" not in tokens
    assert "॥" not in tokens
    assert "21" in tokens
    assert "60" in tokens


def test_nfc_normalization_and_lowercasing() -> None:
    """NFD decomposed characters are NFC-normalized and ASCII is lowercased."""
    nfd_text = unicodedata.normalize("NFD", "लाड़ली Scheme 2026")
    tokens = tokenize(nfd_text)
    assert tokens == [unicodedata.normalize("NFC", "लाड़ली"), "scheme", "2026"]


def test_optional_stopword_filtering() -> None:
    """Hindi and English stopwords are removed by default and kept when disabled."""
    text = "What is the लाड़ली बहना योजना और पात्रता"
    assert tokenize(text, remove_stopwords=True) == ["लाड़ली", "बहना", "योजना", "पात्रता"]
    assert tokenize(text, remove_stopwords=False) == [
        "what",
        "is",
        "the",
        "लाड़ली",
        "बहना",
        "योजना",
        "और",
        "पात्रता",
    ]


def test_tokenize_for_fts_space_joined() -> None:
    """tokenize_for_fts returns space-joined pre-tokenized text."""
    assert tokenize_for_fts("लाड़ली बहना योजना।") == "लाड़ली बहना योजना"
    assert tokenize_for_fts("   ") == ""
