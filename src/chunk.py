"""
Split cleaned document text into retrieval chunks.

Design choice: these are policy manuals with real internal structure
(roman-numeral or lettered top-level sections: "A. Applicability",
"I. Purpose", numbered sub-items: "1) Acceptable Use"). A naive fixed-size
sliding window would cut mid-sentence and, worse, mid-rule - bad for a
policy lookup tool where "does this apply to volunteers" needs the whole
relevant clause intact. So: split on top-level heading boundaries first,
then only fall back to fixed-size windows if a resulting section is
still too long for one chunk.

Each chunk stores its source doc_id and the heading it fell under, so the
answer step can cite "OM-500, Section D (Unacceptable Use)" instead of
just a doc name.
"""
import json
import pathlib
import re

BASE_DIR = pathlib.Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"

TOP_HEADING = re.compile(r"^(?:[A-Z]\.|[IVXLC]+\.)\s+\S")
MAX_CHUNK_CHARS = 1000
OVERLAP_CHARS = 150


def split_into_sections(text: str) -> list[dict]:
    lines = text.split("\n")
    sections: list[dict] = []
    current_heading = "Preamble"
    current_lines: list[str] = []

    def flush():
        body = "\n".join(current_lines).strip()
        if body:
            sections.append({"heading": current_heading, "text": body})

    for line in lines:
        if TOP_HEADING.match(line):
            flush()
            current_heading = line.strip()
            current_lines = [line]
        else:
            current_lines.append(line)
    flush()
    return sections


def window_chunks(text: str, max_chars: int, overlap: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks


def chunk_document(doc_id: str, text: str) -> list[dict]:
    sections = split_into_sections(text)
    chunks = []
    for i, section in enumerate(sections):
        pieces = window_chunks(section["text"], MAX_CHUNK_CHARS, OVERLAP_CHARS)
        for j, piece in enumerate(pieces):
            chunks.append(
                {
                    "id": f"{doc_id}::{i}::{j}",
                    "doc_id": doc_id,
                    "heading": section["heading"],
                    "text": piece,
                }
            )
    return chunks


def chunk_all() -> list[dict]:
    all_chunks = []
    for txt_path in sorted(PROCESSED_DIR.glob("*.txt")):
        doc_id = txt_path.stem
        text = txt_path.read_text(encoding="utf-8")
        doc_chunks = chunk_document(doc_id, text)
        all_chunks.extend(doc_chunks)
        print(f"[ok] {doc_id}: {len(doc_chunks)} chunks")

    out_path = PROCESSED_DIR / "chunks.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c) + "\n")
    print(f"[ok] wrote {len(all_chunks)} chunks -> {out_path}")
    return all_chunks


if __name__ == "__main__":
    chunk_all()
