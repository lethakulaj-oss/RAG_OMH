"""
Build a retrieval index over the chunks.

Design choice: TF-IDF + cosine similarity (scikit-learn) instead of a
neural embedding model. For 4 short policy documents (~100 chunks total),
a dense embedding model is overkill and adds dependencies (a downloaded
model, GPU/CPU cost, non-determinism) for no real benefit - these documents
use fairly literal, consistent vocabulary ("Internet", "e-mail", "iPad",
"AI"), which is exactly the case where lexical (TF-IDF) retrieval does
well. It's also fully local: no API key needed just to search.

This is a real trade-off, not a shortcut - see WRITEUP.md for when a
proper embedding model would be worth switching to.

The index is saved as a pickle containing the fitted vectorizer, the
sparse matrix, and the parallel list of chunk dicts, so query.py doesn't
need to re-fit anything at query time.
"""
import json
import pathlib
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer

BASE_DIR = pathlib.Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
INDEX_PATH = PROCESSED_DIR / "index.pkl"


def load_chunks() -> list[dict]:
    path = PROCESSED_DIR / "chunks.jsonl"
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def build_index() -> None:
    chunks = load_chunks()
    texts = [c["text"] for c in chunks]

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),  # bigrams help match phrases like "personal use"
        max_df=0.9,          # drop terms that appear in almost every chunk
    )
    matrix = vectorizer.fit_transform(texts)

    with INDEX_PATH.open("wb") as f:
        pickle.dump({"vectorizer": vectorizer, "matrix": matrix, "chunks": chunks}, f)

    print(f"[ok] indexed {len(chunks)} chunks, vocab size {len(vectorizer.vocabulary_)}")
    print(f"[ok] saved -> {INDEX_PATH}")


if __name__ == "__main__":
    build_index()
