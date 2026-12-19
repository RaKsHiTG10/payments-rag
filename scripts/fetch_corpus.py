"""Download the public Wikipedia articles used as the knowledge base.

Text is CC BY-SA 4.0 (see README). Only plain-text extracts are stored locally;
the raw corpus is not committed, so this script makes the project reproducible.
"""
import json
import pathlib
import sys
import time

import requests

TITLES = [
    "Unified Payments Interface", "National Electronic Funds Transfer",
    "Real-time gross settlement", "Immediate Payment Service", "Payment gateway",
    "Chargeback", "Tokenization (data security)",
    "Payment Card Industry Data Security Standard", "3-D Secure", "EMV",
    "Interchange fee", "Acquiring bank", "Merchant account",
    "Automated clearing house", "Open banking", "Know your customer",
    "Money laundering", "SWIFT", "Credit card", "Debit card", "Mobile payment",
    "Payment service provider",
]
API = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "payments-rag-demo/0.1 (educational project)"}


def fetch(title: str, retries: int = 6) -> dict:
    params = {"action": "query", "format": "json", "prop": "extracts|info",
              "explaintext": 1, "redirects": 1, "inprop": "url", "titles": title}
    for attempt in range(retries):
        r = requests.get(API, params=params, headers=HEADERS, timeout=30)
        if r.status_code != 429:
            break
        wait = int(r.headers.get("Retry-After", 5 * (attempt + 1)))  # back off politely
        time.sleep(wait)
    r.raise_for_status()
    page = next(iter(r.json()["query"]["pages"].values()))
    if "extract" not in page:
        raise ValueError(f"no extract for {title}")
    return {"title": page["title"], "url": page["fullurl"], "text": page["extract"]}


def _slug(title: str) -> str:
    return title.lower().replace(" ", "_").replace("/", "_").replace("(", "").replace(")", "")


def main(out: str = "data/raw") -> None:
    out_dir = pathlib.Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for t in TITLES:
        if any(out_dir.glob(f"{_slug(t)}.json")):
            continue  # already downloaded
        try:
            doc = fetch(t)
        except Exception as exc:  # keep going; report at the end
            print(f"FAILED {t}: {exc}", file=sys.stderr)
            continue
        (out_dir / f"{_slug(doc['title'])}.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1))
        print(f"{doc['title']:55s} {len(doc['text'].split()):6d} words")
        time.sleep(1.5)


if __name__ == "__main__":
    main(*sys.argv[1:])
