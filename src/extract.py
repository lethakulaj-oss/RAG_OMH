"""
Extract and clean text from the downloaded policy PDFs.

Why pdfplumber: these are small, text-based (not scanned) government PDFs,
so no OCR is needed. pdfplumber gives word-level bounding boxes which we
use to reconstruct lines by y-position, avoiding the mid-word line-break
artifacts that the default text extractor produces on these two-column
header layouts.

Cleaning strategy (see WRITEUP.md for the "what broke" story):
  1. Every page repeats a boilerplate header/footer block: doc title,
     "Date Issued", transmittal number, "Page X of Y", "Section #",
     the section code again, etc. Left in, this junk would get embedded
     and pollute retrieval (every chunk would look similar because they
     all contain the same header words). We detect and strip lines that
     recur near-identically across most pages of a document.
  2. First-page-only header lines ("Date issued Page Section #", date row,
     separator lines) that escape the repetition detector are caught by
     an explicit HEADER_PATTERNS regex.
  3. Hyphenated line-break artifacts ("com-\\npliance" -> "compliance").
  4. Mid-word line-break artifacts ("Accepta\\nble" -> "Acceptable").
  5. Collapse repeated blank lines / normalize whitespace.

Output: one cleaned .txt file per document in data/processed/, plus a
combined chunks.jsonl produced by chunk.py (separate step, separate
concern) so extraction and chunking can be inspected/debugged independently.
"""
import json
import pathlib
import re
from collections import Counter

import pdfplumber

BASE_DIR = pathlib.Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

HYPHEN_LINEBREAK = re.compile(r"(\w)-\n(\w)")
MULTI_BLANK = re.compile(r"\n{3,}")
# Mid-word line break: lowercase letter at end of line, lowercase at start of next
# e.g. "Accepta\nble" -> "Acceptable", "bur\neaus" -> "bureaus"
MIDWORD_LINEBREAK = re.compile(r"([a-z])\n([a-z])")
# Explicit header/footer patterns that appear on page 1 only and escape repetition detection
HEADER_PATTERNS = re.compile(
    r"^\s*(Date\s+issued\s+Page\s+Section\s*#"   # column header row
    r"|\d{1,2}/\d{1,2}/\d{2,4}\s+\d+\s+of\s+\d+.*"  # date + page number row
    r"|_{5,}"                                    # separator line
    r"|Policy\s+Owner\s*:?"                      # "Policy Owner:" label
    r")\s*$",
    re.IGNORECASE,
)


def _page_lines(pdf_path: pathlib.Path) -> list[list[str]]:
    """Return a list of pages, each a list of stripped non-empty lines.

    These PDFs have a two-column header layout that causes pdfplumber to
    fragment words across lines (e.g. 'Accepta' / 'ble'). We use
    extract_words() to get word-level bounding boxes, group words by their
    vertical position (top), and rebuild lines by joining words on the same
    row - this avoids the mid-word line-break artifacts.
    """
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            words = page.extract_words(keep_blank_chars=False, use_text_flow=True)
            if not words:
                pages.append([])
                continue
            # Group words by rounded y-position (same line = within 3pt)
            rows: dict[int, list[str]] = {}
            for w in words:
                row_key = round(w["top"] / 3) * 3
                rows.setdefault(row_key, []).append(w["text"])
            lines = []
            for key in sorted(rows):
                line = " ".join(rows[key]).strip()
                if line:
                    lines.append(line)
            pages.append(lines)
    return pages


_DIGITS = re.compile(r"\d+")


def _normalize(line: str) -> str:
    """Collapse digit runs so 'Page 2 of 6' and 'Page 3 of 6' compare equal.

    Without this, a "Page N of M" footer never repeats verbatim (N changes
    every page) and slips straight through a naive exact-match repetition
    check - this was caught by tests/test_pipeline.py during development,
    see WRITEUP.md.
    """
    return _DIGITS.sub("#", line)


def _find_boilerplate_keys(pages: list[list[str]]) -> set[str]:
    """
    A (normalized) line is boilerplate if it appears on a majority of pages.
    Short documents (2-8 pages here) still repeat headers on every page, so
    "appears on >= half the pages" is a safe, simple threshold - safer than
    hardcoding exact header strings, which would break the moment a section
    number or page number changes.
    """
    if len(pages) <= 1:
        return set()  # nothing to compare against on a single-page doc
    counts = Counter(_normalize(line) for page in pages for line in set(page))
    threshold = max(2, len(pages) // 2)
    return {key for key, n in counts.items() if n >= threshold}


def clean_document(pages: list[list[str]]) -> str:
    boilerplate_keys = _find_boilerplate_keys(pages)
    kept_lines = []
    for page in pages:
        for line in page:
            if _normalize(line) in boilerplate_keys:
                continue
            if HEADER_PATTERNS.match(line):
                continue
            kept_lines.append(line)
    text = "\n".join(kept_lines)
    text = HYPHEN_LINEBREAK.sub(r"\1\2", text)
    text = MIDWORD_LINEBREAK.sub(r"\1\2", text)
    text = MULTI_BLANK.sub("\n\n", text)
    return text.strip()


def extract_all() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for pdf_path in sorted(RAW_DIR.glob("*.pdf")):
        doc_id = pdf_path.stem
        pages = _page_lines(pdf_path)
        cleaned = clean_document(pages)
        out_path = PROCESSED_DIR / f"{doc_id}.txt"
        out_path.write_text(cleaned, encoding="utf-8")
        manifest[doc_id] = {"pages": len(pages), "chars": len(cleaned)}
        print(f"[ok] {doc_id}: {len(pages)} pages -> {len(cleaned)} chars cleaned")
    (PROCESSED_DIR / "extract_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    extract_all()
