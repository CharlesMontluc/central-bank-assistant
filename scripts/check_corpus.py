"""Sanity checks on the corpus produced by collect.py.

Prints, for each bank and document type, the number of documents per year (expect about 8
meetings a year), flags empty or very short documents, paragraphs that repeat across many
documents (menus, footers, disclaimers), and shows a few random paragraphs to read by eye.

Usage:
    python scripts/check_corpus.py
    python scripts/check_corpus.py --data data --samples 5
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

MIN_PARAGRAPHS = {"statement": 3}   # fewer than this: probably a parsing problem
DEFAULT_MIN_PARAGRAPHS = 10          # minutes and accounts are long documents
REPEATED_IN_DOCS = 0.3      # a paragraph found in more than 30% of documents is boilerplate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--samples", type=int, default=3, help="random paragraphs to print per bank")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    docs = [json.loads(line) for line in open(args.data / "documents.jsonl", encoding="utf-8")]
    problems = 0

    print(f"{len(docs)} documents\n")
    print("Documents per year (expect about 8 a year per bank and type):")
    counts: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for doc in docs:
        counts[(doc["bank"], doc["doc_type"])][doc["date"][:4]] += 1
    years = sorted({doc["date"][:4] for doc in docs})
    print(f"  {'bank/type':<18}" + "".join(f"{y:>6}" for y in years) + f"{'total':>7}")
    for key in sorted(counts):
        row = counts[key]
        print(f"  {key[0] + '/' + key[1]:<18}" + "".join(f"{row.get(y, 0):>6}" for y in years)
              + f"{sum(row.values()):>7}")

    print("\nShort documents (possible parsing problems):")
    short = [d for d in docs
             if len(d["paragraphs"]) < MIN_PARAGRAPHS.get(d["doc_type"], DEFAULT_MIN_PARAGRAPHS)]
    for doc in short:
        print(f"  {doc['doc_id']}: {len(doc['paragraphs'])} paragraphs  {doc['url']}")
    if not short:
        print("  none")
    problems += len(short)

    print("\nDates outside the expected format or duplicated ids:")
    ids = Counter(d["doc_id"] for d in docs)
    bad = [d["doc_id"] for d in docs if len(d["date"]) != 10 or d["date"][4] != "-"]
    dupes = [i for i, n in ids.items() if n > 1]
    for item in bad + dupes:
        print(f"  {item}")
    if not bad and not dupes:
        print("  none")
    problems += len(bad) + len(dupes)

    print("\nParagraphs repeated across many documents (boilerplate to filter in collect.py):")
    seen_in: Counter = Counter()
    for doc in docs:
        for text in {p["text"] for p in doc["paragraphs"]}:
            seen_in[text] += 1
    threshold = max(3, int(REPEATED_IN_DOCS * len(docs)))
    repeated = [(t, n) for t, n in seen_in.most_common() if n >= threshold]
    for text, n in repeated[:15]:
        print(f"  in {n} docs: {text[:110]}")
    if not repeated:
        print("  none")
    problems += len(repeated)

    rng = random.Random(args.seed)
    print("\nRandom paragraphs to read by eye:")
    for bank in sorted({d["bank"] for d in docs}):
        pool = [(d["doc_id"], p) for d in docs if d["bank"] == bank for p in d["paragraphs"]]
        for doc_id, para in rng.sample(pool, min(args.samples, len(pool))):
            print(f"  [{doc_id} §{para['n']}] {para['text'][:300]}")

    print(f"\n{problems} problem(s) flagged" if problems else "\nNo problems flagged")


if __name__ == "__main__":
    main()
