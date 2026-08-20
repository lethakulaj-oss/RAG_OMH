"""
Download the fixed set of OMH Official Policy Manual PDFs into data/raw/.

Kept deliberately dumb: a static list of (doc_id, url) pairs, not a crawler.
The assignment says "use only these documents," so there is no reason to be
clever about discovering more.
"""
import pathlib
import sys

import requests

RAW_DIR = pathlib.Path(__file__).resolve().parent.parent / "data" / "raw"

DOCUMENTS = {
    "I-100": "https://omh.ny.gov/omhweb/policymanual/i-100intranet.pdf",
    "OM-500": "https://omh.ny.gov/omhweb/policymanual/om-500.pdf",
    "OM-505": "https://omh.ny.gov/omhweb/policymanual/om-505.pdf",
    "PC-522": "https://omh.ny.gov/omhweb/policymanual/pc-522.pdf",
}


def download_all(force: bool = False) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for doc_id, url in DOCUMENTS.items():
        dest = RAW_DIR / f"{doc_id}.pdf"
        if dest.exists() and not force:
            print(f"[skip] {doc_id} already at {dest}")
            continue
        print(f"[get]  {doc_id} <- {url}")
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        dest.write_bytes(resp.content)
        print(f"       saved {len(resp.content):,} bytes -> {dest}")


if __name__ == "__main__":
    download_all(force="--force" in sys.argv)
