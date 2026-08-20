"""
Ask a question, retrieve grounded chunks, and generate a cited answer.

Usage:
    python src/query.py "Can I use my personal Gmail on an OMH computer?"
    python src/query.py "..." --top-k 5 --no-llm   # retrieval only, no API call

Generation: if ANTHROPIC_API_KEY is set, the top-k retrieved chunks are
passed to Claude with an instruction to answer ONLY from the provided
context and to cite [doc_id, heading] after each claim. If no API key is
set (or --no-llm is passed), the script falls back to an "extractive"
mode: it just prints the top retrieved chunks with their citations, so
the tool is still usable/demoable without any API credentials.
"""
import argparse
import os
import pathlib
import pickle
import sys

from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = pathlib.Path(__file__).resolve().parent.parent
INDEX_PATH = BASE_DIR / "data" / "processed" / "index.pkl"

SYSTEM_PROMPT = (
    "You answer questions about New York State OMH policy using ONLY the "
    "excerpts provided below. Each excerpt is labeled with its document ID "
    "and section heading.\n\n"
    "Rules:\n"
    "- If the excerpts do not contain the answer, say so plainly. Do not guess.\n"
    "- After every factual claim, cite the source like this: (OM-500, Section A).\n"
    "- Be concise. This is an internal policy lookup tool, not a chat assistant.\n"
)


def load_index() -> dict:
    if not INDEX_PATH.exists():
        sys.exit(
            "No index found. Run, in order:\n"
            "  python src/download.py\n"
            "  python src/extract.py\n"
            "  python src/chunk.py\n"
            "  python src/embed_store.py\n"
        )
    with INDEX_PATH.open("rb") as f:
        return pickle.load(f)


def retrieve(question: str, index: dict, top_k: int) -> list[dict]:
    q_vec = index["vectorizer"].transform([question])
    sims = cosine_similarity(q_vec, index["matrix"])[0]
    ranked = sorted(range(len(sims)), key=lambda i: sims[i], reverse=True)
    results = []
    for i in ranked[:top_k]:
        chunk = dict(index["chunks"][i])
        chunk["score"] = float(sims[i])
        results.append(chunk)
    return results


def format_context(chunks: list[dict]) -> str:
    blocks = []
    for c in chunks:
        blocks.append(f"[{c['doc_id']} | {c['heading']}]\n{c['text']}")
    return "\n\n---\n\n".join(blocks)


def generate_with_claude(question: str, chunks: list[dict]) -> str:
    import requests

    api_key = os.environ["ANTHROPIC_API_KEY"]
    context = format_context(chunks)
    payload = {
        "model": "claude-sonnet-4-6",
        "max_tokens": 500,
        "system": SYSTEM_PROMPT,
        "messages": [
            {
                "role": "user",
                "content": f"Context:\n\n{context}\n\nQuestion: {question}",
            }
        ],
    }
    resp = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json=payload,
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    return "".join(block["text"] for block in data["content"] if block["type"] == "text")


def print_extractive(chunks: list[dict]) -> None:
    print("(No ANTHROPIC_API_KEY set - showing retrieved excerpts instead of a generated answer.)\n")
    for c in chunks:
        print(f"[{c['doc_id']} | {c['heading']}]  (score={c['score']:.3f})")
        print(c["text"].strip())
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question over the OMH policy manual.")
    parser.add_argument("question", help="Your question, in quotes.")
    parser.add_argument("--top-k", type=int, default=4, help="Number of chunks to retrieve.")
    parser.add_argument("--no-llm", action="store_true", help="Skip generation, print raw retrieved chunks.")
    args = parser.parse_args()

    index = load_index()
    chunks = retrieve(args.question, index, args.top_k)

    if not chunks:
        print("Nothing relevant found in the indexed documents.")
        return

    if args.no_llm or "ANTHROPIC_API_KEY" not in os.environ:
        print_extractive(chunks)
        return

    answer = generate_with_claude(args.question, chunks)
    print(answer)
    print("\n--- sources considered ---")
    for c in chunks:
        print(f"  {c['doc_id']} | {c['heading']}  (score={c['score']:.3f})")


if __name__ == "__main__":
    main()
