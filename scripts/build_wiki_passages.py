"""Build a JSONL file of Wikipedia intro passages for the spoken-QA retriever.

Streams the public `wikimedia/wikipedia` dataset from Hugging Face and keeps
the first paragraph of each article, so nothing large is downloaded up front.

    python scripts/build_wiki_passages.py --n 50000
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50_000)
    ap.add_argument("--snapshot", default="20231101.en")
    ap.add_argument("--out", default=str(ROOT / "data" / "wiki_passages.jsonl"))
    args = ap.parse_args()

    from datasets import load_dataset

    stream = load_dataset("wikimedia/wikipedia", args.snapshot, split="train", streaming=True)
    # take() bounds the stream; some articles are skipped, so allow twice as many.
    written = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for article in stream.take(args.n * 2):
            intro = next((p.strip() for p in article["text"].split("\n") if len(p.strip()) > 80), "")
            if not intro:
                continue
            f.write(json.dumps({"title": article["title"], "text": intro}, ensure_ascii=False) + "\n")
            written += 1
            if written >= args.n:
                break
    print(f"wrote {written} passages to {args.out}")
    # The streaming reader can leave a background thread alive; exit explicitly.
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
