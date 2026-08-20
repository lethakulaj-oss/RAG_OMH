"""
Unit tests for extract.py / chunk.py logic, using a small hand-built fixture
that mimics the page structure of the real OMH PDFs (repeated header/footer
boilerplate, lettered top-level sections, numbered sub-items). This lets the
cleaning and chunking logic be verified without hitting the network or
requiring the real PDFs to be downloaded first.

Run with: pytest tests/
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))

from extract import clean_document  # noqa: E402
from chunk import chunk_document  # noqa: E402

# Mimics: a repeated header/footer ("OM-500", "Page N of 6") on every page,
# plus real lettered top-level sections and a numbered sub-item, which is
# the actual structure of the OMH policy PDFs.
FIXTURE_PAGES = [
    [
        "Official Policy Manual",
        "Section # OM-500",
        "A. Applicability",
        "This policy applies to all bureaus and facilities within OMH.",
    ],
    [
        "OM-500",
        "Page 2 of 6",
        "B. Policy Statement",
        "OMH encourages its workforce to use the Internet in support of work.",
        "OM-500",
        "Page 2 of 6",
    ],
    [
        "OM-500",
        "Page 3 of 6",
        "C. Definitions",
        "1. Artificial Intelligence (AI) means a machine-based system.",
        "OM-500",
        "Page 3 of 6",
    ],
]


def test_clean_document_strips_repeated_boilerplate():
    cleaned = clean_document(FIXTURE_PAGES)
    assert "Page 2 of 6" not in cleaned
    assert "Page 3 of 6" not in cleaned
    # the repeated bare "OM-500" footer line (pages 2 & 3) should be gone;
    # the one-off "Section # OM-500" title line on page 1 is legitimate
    # content (it's never repeated) and should survive.
    assert "\nOM-500\n" not in f"\n{cleaned}\n".replace("Section # OM-500", "")
    assert "Section # OM-500" in cleaned


def test_clean_document_keeps_real_content():
    cleaned = clean_document(FIXTURE_PAGES)
    assert "A. Applicability" in cleaned
    assert "B. Policy Statement" in cleaned
    assert "Artificial Intelligence (AI)" in cleaned


def test_chunk_document_splits_on_top_level_headings():
    cleaned = clean_document(FIXTURE_PAGES)
    chunks = chunk_document("OM-500", cleaned)
    headings = {c["heading"] for c in chunks}
    assert "A. Applicability" in headings
    assert "B. Policy Statement" in headings
    assert "C. Definitions" in headings


def test_chunk_document_respects_max_size():
    long_section = "A. Applicability\n" + ("word " * 500)
    chunks = chunk_document("TEST", long_section)
    for c in chunks:
        assert len(c["text"]) <= 1000 + 1  # MAX_CHUNK_CHARS tolerance


def test_every_chunk_has_required_fields():
    cleaned = clean_document(FIXTURE_PAGES)
    for c in chunk_document("OM-500", cleaned):
        assert set(c.keys()) == {"id", "doc_id", "heading", "text"}
        assert c["doc_id"] == "OM-500"
        assert c["text"].strip()
