# OMH Policy Manual RAG

A small command-line RAG (Retrieval-Augmented Generation) tool that answers
questions grounded in four OMH Official Policy Manual PDFs, with citations
back to the specific document and section.

Documents indexed: `I-100`, `OM-500`, `OM-505`, `PC-522`.

## How it works

```
download.py  -> data/raw/*.pdf          (fetch the 4 fixed PDFs)
extract.py   -> data/processed/*.txt    (pdfplumber text + boilerplate cleanup)
chunk.py     -> data/processed/chunks.jsonl   (section-aware chunking)
embed_store.py -> data/processed/index.pkl    (TF-IDF index)
query.py     -> CLI: ask a question, get a cited answer
```

See `WRITEUP.md` for why each of these choices was made and what broke
along the way.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Build the index (run once)

```bash
python src/download.py
python src/extract.py
python src/chunk.py
python src/embed_store.py
```

Each step writes into `data/`, which is git-ignored (regenerated, not
source). Re-run `download.py --force` if you need to refresh the PDFs.

## Ask a question

With an Anthropic API key, you get a generated, cited answer:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
python src/query.py "Can I check my personal Gmail on an OMH work computer?"
```

Without a key (or with `--no-llm`), the tool falls back to printing the
raw top retrieved chunks with their citations — no API access required to
demo retrieval:

```bash
python src/query.py "Can staff share iPad login information with clients?" --no-llm
```

Flags:
- `--top-k N` — how many chunks to retrieve (default 4)
- `--no-llm` — skip generation, just show retrieved excerpts

## Tests

```bash
pip install pytest
pytest tests/
```

Tests cover the cleaning/chunking logic against a realistic fixture that
mimics the repeated header/footer structure of the real PDFs — no network
or downloaded PDFs required to run them.

## Model / API setup

- Retrieval: local TF-IDF (scikit-learn), no external service required.
- Generation: Claude via the Anthropic Messages API
  (`model: claude-sonnet-4-6`), called directly with `requests`. Requires
  `ANTHROPIC_API_KEY` in the environment. No key -> extractive fallback
  mode still works.

## Known limitations

See "What I'd do with more time" in `WRITEUP.md`. Short version: TF-IDF
retrieval can miss on short/ambiguous queries where the relevant chunk
doesn't share much vocabulary with the question, and headings only split
on top-level (lettered/roman-numeral) sections, not numbered sub-items.
