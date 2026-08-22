# Writeup

## What I built

A CLI RAG pipeline over the 4 fixed OMH policy PDFs: download -> extract/clean
-> chunk -> index -> query. Each stage writes an inspectable artifact to
`data/processed/` so I could debug retrieval quality without re-running
everything, and each stage is a separate, independently-testable module
rather than one monolithic script.

## Tools and why

- **pdfplumber** for extraction. These PDFs are small, text-based (not
  scanned), so no OCR is needed. pdfplumber gives page-level text and
  handles the header/footer layout of these documents more reliably than
  PyPDF2 in my testing.
- **TF-IDF + cosine similarity (scikit-learn)** for retrieval, instead of a
  neural embedding model. With ~30-40 chunks total across 4 short documents,
  a dense embedding model is a heavier dependency (model download, more
  moving parts, non-determinism) for content that's mostly literal,
  consistent vocabulary ("Internet," "e-mail," "iPad," "AI") — exactly the
  regime where lexical retrieval is competitive. It's also fully local, so
  retrieval can be demoed and tested with no API key. This is a real
  trade-off, not a shortcut (see "what I'd do with more time" below).
- **Google Gemini (`gemini-3.6-flash`) via the Generative Language API**
  (`requests`, not the SDK) for generation, so the dependency footprint
  stays small. The system prompt instructs the model to answer only from
  the retrieved excerpts and cite `(doc_id, heading)` after each claim,
  and to say so plainly if the excerpts don't contain the answer.
- **Section-aware chunking** instead of a fixed-size sliding window. These
  are policy documents with real internal structure (lettered/roman-numeral
  top-level sections), and a naive window would cut mid-rule — bad for a
  tool whose whole point is "does this apply to me," where the answer often
  depends on a clause staying intact. I split on top-level headings first
  and only fall back to a fixed-size window (1000 chars, 150 overlap) if a
  section is still too long.

## How I cleaned the PDFs

Every page of these PDFs repeats a boilerplate block: title, "Date Issued,"
transmittal number, "Page X of Y," "Section #," the section code again.
Left in, this junk gets embedded into every chunk and pollutes retrieval —
every chunk starts looking similar because they share the same header
words. My approach: treat a line as boilerplate if it recurs on a majority
of a document's pages, and strip it before chunking.

**What broke (page number normalization):** my first version compared lines
for exact repetition, and it completely missed page footers like "Page 2 of
6" — because the page number changes, "Page 2 of 6" and "Page 3 of 6" are
different strings and never repeat verbatim, so they sailed straight through
the filter. I caught this with a unit test (`tests/test_pipeline.py`) built
from a small fixture that mimics the real PDFs' page structure, before ever
running the real pipeline end to end. The fix: normalize lines by collapsing
digit runs (`Page 2 of 6` and `Page 3 of 6` both become `Page # of #`)
before checking for repetition, so the comparison is structural rather than
literal.

**What broke (first-page header residue):** the repetition-based boilerplate
detector only fires on lines that appear on a majority of pages. The very
first page of each document contains a full header block ("Date issued",
"Page Section #", the date, a separator line) that doesn't repeat on
subsequent pages — so these lines survived into the cleaned text and would
have appeared in retrieved chunks. Fix: added an explicit regex pattern
(`HEADER_PATTERNS`) to strip lines matching the known header/separator
structure regardless of how many pages they appear on.

**What broke (mid-word line breaks):** pdfplumber's default text extraction
on these two-column-header PDFs occasionally broke words across lines (e.g.
`"Accepta\nble Use"`, `"bur\neaus"`). Added a `MIDWORD_LINEBREAK` regex pass
to join lines where a lowercase letter at end of line is immediately followed
by a lowercase letter at the start of the next line.

**Other things I noticed while testing retrieval against real document
text:** a question like "can I check my personal Gmail on a work computer"
sometimes ranked a generic "A. Applicability" section above the actual rule
that names Gmail/Hotmail/Yahoo explicitly, because "personal" and "computer"
are common across many chunks while the Gmail-specific rule is buried inside
a long numbered list. Retrieving a few extra chunks (`--top-k`) and letting
the LLM sort out relevance mostly compensates for this, but it's a real
limitation of TF-IDF on short, everyday-language questions rather than
policy-vocabulary questions.

## What I'd do with more time

- **Better retrieval on paraphrased/everyday questions.** Add a small
  reranking step (or switch to a sentence-embedding model) specifically for
  queries that don't share vocabulary with the source text — TF-IDF's
  weak spot. A hybrid (TF-IDF + embeddings, combined scores) would likely
  fix the Gmail-question miss above without giving up the "no API key
  needed to search" property entirely.
- **Finer-grained headings.** Right now only top-level lettered/roman-numeral
  sections split chunks; numbered sub-items (e.g., "1) Acceptable Use") stay
  merged into their parent section, so citations sometimes say something as
  broad as "OM-500, Section D" when a more specific sub-heading exists. I'd
  extend the heading regex to capture numbered and lettered sub-items too.
- **Answer-level citation checking.** Right now the model is instructed to
  cite sources but nothing verifies the citation actually supports the
  sentence next to it. A cheap guardrail: after generation, check that each
  cited chunk's text has reasonable lexical overlap with the sentence
  citing it, and flag (not silently fix) mismatches.
- **Evaluation set.** I'd write down ~15-20 real questions with their
  expected source section, and turn "does retrieval find the right chunk"
  into a scored regression test rather than something I check by eye.
- **Handle scanned/rotated pages gracefully.** These 4 PDFs happened to be
  clean text PDFs. `extract.py` doesn't check for that — a scanned or
  low-text-density page would silently produce an empty/near-empty chunk.
  I'd add a check (e.g., extracted-chars-per-page below a threshold) that
  flags a page as "needs OCR" instead of quietly indexing nothing.
