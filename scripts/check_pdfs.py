"""Inspect all PDFs in data/raw for text extractability, script ratios, and OCR/font issues."""

import csv
from pathlib import Path

import pymupdf

RAW_DIR = Path("data/raw")
SOURCES_CSV = Path("data/sources.csv")
REPORT_CSV = Path("data/extraction_report.csv")


def load_languages(sources_path: Path) -> dict[str, str]:
    """Map relative PDF paths from data/sources.csv to their declared language."""
    if not sources_path.is_file():
        return {}
    with sources_path.open("r", encoding="utf-8", newline="") as f:
        return {
            row["file_name"].replace("\\", "/"): row["language"].strip()
            for row in csv.DictReader(f)
        }


def analyze_pdf(pdf_path: Path, language: str) -> dict[str, str | int | float]:
    """Extract text metrics and assign an extraction verdict for a single PDF."""
    rel_path = pdf_path.as_posix()
    doc = pymupdf.open(pdf_path)
    pages = len(doc)

    total_chars = 0
    pages_under_50 = 0
    devanagari_letters = 0
    latin_letters = 0
    total_letters = 0
    odd_latin1_chars = 0

    for page in doc:
        text = page.get_text("text")
        stripped_len = len(text.strip())
        total_chars += stripped_len
        if stripped_len < 50:
            pages_under_50 += 1
        for ch in text:
            code = ord(ch)
            if ch.isalpha():
                total_letters += 1
                if 0x0900 <= code <= 0x097F:
                    devanagari_letters += 1
                elif (65 <= code <= 90) or (97 <= code <= 122):
                    latin_letters += 1
            if 0x0080 <= code <= 0x024F:
                odd_latin1_chars += 1

    doc.close()

    avg_chars = round(total_chars / pages, 1) if pages else 0.0
    pct_under_50 = round((pages_under_50 / pages) * 100, 1) if pages else 100.0
    pct_devanagari = round((devanagari_letters / total_letters) * 100, 1) if total_letters else 0.0
    pct_latin = round((latin_letters / total_letters) * 100, 1) if total_letters else 0.0
    odd_ratio = (odd_latin1_chars / total_chars) if total_chars else 0.0

    if avg_chars < 50 or pct_under_50 >= 50.0:
        verdict = "SCANNED_NEEDS_OCR"
    elif language.lower() == "hindi" and pct_devanagari < 40.0 and (
        pct_latin > 20.0 or odd_ratio > 0.02
    ):
        verdict = "LEGACY_FONT_SUSPECT"
    else:
        verdict = "OK"

    return {
        "file": rel_path,
        "pages": pages,
        "avg_chars_per_page": avg_chars,
        "pct_pages_under_50_chars": pct_under_50,
        "pct_devanagari": pct_devanagari,
        "pct_latin": pct_latin,
        "verdict": verdict,
    }


def main() -> None:
    """Scan data/raw PDFs, print a summary table, and write data/extraction_report.csv."""
    languages = load_languages(SOURCES_CSV)
    pdfs = sorted(RAW_DIR.rglob("*.pdf"))
    rows = [analyze_pdf(pdf, languages.get(pdf.as_posix(), "")) for pdf in pdfs]

    fieldnames = [
        "file",
        "pages",
        "avg_chars_per_page",
        "pct_pages_under_50_chars",
        "pct_devanagari",
        "pct_latin",
        "verdict",
    ]
    with REPORT_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    header = (
        f"{'File':<62} {'Pages':>5} {'AvgChr':>7} {'<50%':>6} "
        f"{'Dev%':>6} {'Lat%':>6} {'Verdict'}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{str(r['file']):<62} {r['pages']:>5} {r['avg_chars_per_page']:>7} "
            f"{r['pct_pages_under_50_chars']:>6} {r['pct_devanagari']:>6} "
            f"{r['pct_latin']:>6} {r['verdict']}"
        )
    print(f"\nWrote {len(rows)} rows to {REPORT_CSV}")


if __name__ == "__main__":
    main()
