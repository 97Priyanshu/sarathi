"""Tests for paragraph-aware, page-scoped Hindi and English chunking."""

from __future__ import annotations

from app.ingest.chunk import chunk_page, chunk_pages, guess_language
from app.ingest.extract import ExtractedPage


def test_chunk_page_english_respects_paragraphs_and_overlap() -> None:
    """English text is chunked near target_chars with overlap and no mid-word splits."""
    para = (
        "Pradhan Mantri Awas Yojana provides affordable housing to urban poor families. "
        "Eligible beneficiaries receive central assistance for house construction."
    )
    text = "\n\n".join([para] * 12)

    chunks = chunk_page(page_number=3, text=text, target_chars=600, overlap_chars=100)

    assert len(chunks) >= 3
    for idx, ch in enumerate(chunks):
        assert ch.page == 3
        assert ch.index == idx
        assert ch.language == "en"
        assert len(ch.text) <= 600
        # No partial leading/trailing word fragments from 'Pradhan' or 'construction.'
        assert not ch.text.startswith("adhan")

    # Verify overlap between consecutive chunks
    tail_words = chunks[0].text.split()[-4:]
    assert " ".join(tail_words) in chunks[1].text


def test_chunk_page_hindi_splits_on_danda_and_preserves_devanagari() -> None:
    """Hindi text splits on '।' without breaking Devanagari words or matras."""
    sentence = (
        "मुख्यमंत्री लाड़ली बहना योजना के अंतर्गत पात्र महिलाओं को प्रतिमाह आर्थिक सहायता प्रदान की जाती है। "
    )
    long_para = sentence * 15

    chunks = chunk_page(page_number=1, text=long_para, target_chars=500, overlap_chars=100)

    assert len(chunks) >= 3
    for ch in chunks:
        assert ch.page == 1
        assert ch.language == "hi"
        assert len(ch.text) <= 500
        # Ensure Devanagari words are never split mid-word (every word is a valid whole word)
        for word in ch.text.split():
            assert not word.startswith(("ा", "ि", "ी", "ु", "ू", "े", "ै", "ो", "ौ", "्", "ं"))


def test_chunk_pages_never_crosses_page_boundaries() -> None:
    """Chunks from different pages never merge across page boundaries."""
    pages = [
        ExtractedPage(page_number=1, text="Page one content about scheme eligibility."),
        ExtractedPage(page_number=2, text="Page two content about application documents."),
    ]
    chunks = chunk_pages(pages, target_chars=1200, overlap_chars=150)

    assert len(chunks) == 2
    assert chunks[0].page == 1
    assert chunks[0].index == 0
    assert chunks[1].page == 2
    assert chunks[1].index == 0


def test_guess_language_variants() -> None:
    """Language guesser distinguishes Hindi, English, and Hinglish."""
    assert guess_language("यह एक सरकारी योजना है।") == "hi"
    assert guess_language("This is a central government scheme.") == "en"
    assert guess_language("Ladli Behna Yojana के लिए online registration कैसे करें?") == "hinglish"
