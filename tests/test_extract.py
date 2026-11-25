"""Tests for page-wise PDF text extraction."""

from __future__ import annotations

import logging
from pathlib import Path

import pymupdf
import pytest

from app.ingest.extract import extract_pdf, normalize_text


def _make_test_pdf(path: Path) -> Path:
    """Create a tiny 4-page PDF exercising headers, hyphenation, NFC, and skipping."""
    doc = pymupdf.open()

    # Page 1: valid English text with hyphenation + repeated header/footer
    p1 = doc.new_page()
    p1.insert_text(
        (72, 50),
        "GOVERNMENT SCHEME HEADER\n"
        "This scheme provides financial assis-\n"
        "tance to eligible families across the state for housing and education.\n"
        "OFFICIAL FOOTER",
    )

    # Page 2: too short (< 50 chars after header/footer removal) -> skipped
    p2 = doc.new_page()
    p2.insert_text(
        (72, 50),
        "GOVERNMENT SCHEME HEADER\n"
        "Short note.\n"
        "OFFICIAL FOOTER",
    )

    # Page 3: multi-paragraph text with repeated header/footer
    p3 = doc.new_page()
    p3.insert_text(
        (72, 50),
        "GOVERNMENT SCHEME HEADER\n"
        "Aadhaar verification is mandatory for all applicants applying under the portal.\n"
        "OFFICIAL FOOTER",
    )

    # Page 4: gibberish legacy font / odd Latin-1 chars -> skipped
    p4 = doc.new_page()
    p4.insert_text(
        (72, 50),
        "GOVERNMENT SCHEME HEADER\n"
        + ("Ã¤Ã¶Ã¼ÃŸÃ±Ã©Ã¨ÃªÃ«Ã¯Ã®Ã´Ã» " * 6)
        + "\nOFFICIAL FOOTER",
    )

    doc.save(path)
    doc.close()
    return path


def test_extract_pdf_normalizes_and_filters_pages(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Extract valid pages, drop repeated headers/footers, and skip short/gibberish pages."""
    pdf_path = _make_test_pdf(tmp_path / "sample.pdf")

    with caplog.at_level(logging.INFO):
        result = extract_pdf(pdf_path)

    assert result.page_count == 4
    assert [p.page_number for p in result.pages] == [1, 3]
    assert [s.page_number for s in result.skipped_pages] == [2, 4]

    page1_text = result.pages[0].text
    assert "GOVERNMENT SCHEME HEADER" not in page1_text
    assert "OFFICIAL FOOTER" not in page1_text
    assert "assistance" in page1_text

    page3_text = result.pages[1].text
    assert "Aadhaar verification is mandatory" in page3_text

    assert normalize_text("Resume\u0301") == "Resumé"

    assert "under_50_chars" in result.skipped_pages[0].reason
    assert "gibberish" in result.skipped_pages[1].reason
    assert "Skipping sample.pdf page 2" in caplog.text
    assert "Skipping sample.pdf page 4" in caplog.text
