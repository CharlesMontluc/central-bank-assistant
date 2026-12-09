"""Sanity checks on the corpus produced by collect.py.

Prints, for each bank and document type, the number of documents per year (expect about 8
meetings a year), flags empty or very short documents, paragraphs that repeat across many
documents (menus, footers, disclaimers), and shows a few random paragraphs to read by eye.

Usage:
    python scripts/check_corpus.py
    python scripts/check_corpus.py --data data --samples 5 --seed 42
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

MIN_PARAGRAPHS = {"statement": 3}   # fewer than this: probably a parsing problem
DEFAULT_MIN_PARAGRAPHS = 10          # minutes and accounts are long documents
REPEATED_IN_DOCS = 0.3      # a paragraph found in 30% or more of the documents of its bank and type


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--samples", type=int, default=3, help="random paragraphs to print per bank")
    parser.add_argument("--seed", type=int, default=42)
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

    # Text decoded with the wrong charset: UTF-8 read as Latin-1 turns "—" into "â€”" and "é" into "Ã©".
    print("\nParagraphs with broken characters (wrong text encoding):")
    broken = [(d["doc_id"], p["n"]) for d in docs for p in d["paragraphs"] if re.search(r"â€|Ã[\x80-\xbf©¨]|Â ", p["text"])]
    for doc_id, n in broken[:10]:
        print(f"  {doc_id} §{n}")
    if len(broken) > 10:
        print(f"  ... {len(broken) - 10} more")
    if not broken:
        print("  none")
    problems += len(broken)

    print("\nDates outside the expected format or duplicated ids:")
    ids = Counter(d["doc_id"] for d in docs)
    bad = [d["doc_id"] for d in docs if len(d["date"]) != 10 or d["date"][4] != "-"]
    dupes = [i for i, n in ids.items() if n > 1]
    for item in bad + dupes:
        print(f"  {item}")
    if not bad and not dupes:
        print("  none")
    problems += len(bad) + len(dupes)

    # Repeated paragraphs, per bank and document type: a sentence found in most ECB statements is
    # invisible against a threshold computed on all 158 documents. These are listed for review, not
    # counted as problems: some are standard policy wording ("I will now outline in more detail..."),
    # which stays in the corpus, others are page furniture to filter in collect.py.
    print("\nParagraphs repeated across documents of the same bank and type (review; page furniture -> collect.py):")
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for doc in docs:
        groups[(doc["bank"], doc["doc_type"])].append(doc)
    any_repeated = False
    for key in sorted(groups):
        seen_in: Counter = Counter()
        for doc in groups[key]:
            for text in {p["text"] for p in doc["paragraphs"]}:
                seen_in[text] += 1
        threshold = max(3, int(REPEATED_IN_DOCS * len(groups[key])))
        repeated = [(t, n) for t, n in seen_in.most_common() if n >= threshold]
        for text, n in repeated[:5]:
            print(f"  {key[0]}/{key[1]}, in {n} of {len(groups[key])} docs: {text[:100]}")
        if len(repeated) > 5:
            print(f"  {key[0]}/{key[1]}: {len(repeated) - 5} more")
        any_repeated = any_repeated or bool(repeated)
    if not any_repeated:
        print("  none")

    rng = random.Random(args.seed)
    print("\nRandom paragraphs to read by eye:")
    for bank in sorted({d["bank"] for d in docs}):
        pool = [(d["doc_id"], p) for d in docs if d["bank"] == bank for p in d["paragraphs"]]
        for doc_id, para in rng.sample(pool, min(args.samples, len(pool))):
            print(f"  [{doc_id} §{para['n']}] {para['text'][:300]}")

    print(f"\n{problems} problem(s) flagged" if problems else "\nNo problems flagged")


if __name__ == "__main__":
    main()
