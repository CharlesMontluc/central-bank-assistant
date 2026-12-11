"""Compare two versions of documents.jsonl, to check a data refresh before it is committed.

The RAG test questions point to precise passages (document + paragraph number). A refresh must only
add the new meetings: if an existing document changes, or its paragraphs are renumbered, those
passages no longer match. This script lists exactly what changed.

Usage (before committing a refresh):
    git show HEAD:data/documents.jsonl > old_documents.jsonl
    python scripts/compare_corpus.py old_documents.jsonl data/documents.jsonl

Exit status 1 if an existing document changed, 0 if documents were only added.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def load(path: Path) -> dict[str, dict]:
    with open(path, encoding="utf-8") as f:
        return {doc["doc_id"]: doc for doc in map(json.loads, f)}


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    args = parser.parse_args()

    old, new = load(args.old), load(args.new)
    added = sorted(set(new) - set(old))
    removed = sorted(set(old) - set(new))
    changed = []
    for doc_id in sorted(set(old) & set(new)):
        a = [p["text"] for p in old[doc_id]["paragraphs"]]
        b = [p["text"] for p in new[doc_id]["paragraphs"]]
        if a == b:
            continue
        only_spaces = len(a) == len(b) and all(squash(x) == squash(y) for x, y in zip(a, b))
        first_diff = next((i for i, (x, y) in enumerate(zip(a, b), 1) if squash(x) != squash(y)), None)
        changed.append((doc_id, len(a), len(b), only_spaces, first_diff))

    print(f"old: {len(old)} documents, new: {len(new)} documents")
    print(f"\nadded ({len(added)}):")
    for doc_id in added:
        print(f"  {doc_id}: {len(new[doc_id]['paragraphs'])} paragraphs")
    print(f"\nremoved ({len(removed)}):")
    for doc_id in removed:
        print(f"  {doc_id}")
    print(f"\nchanged ({len(changed)}):")
    for doc_id, n_old, n_new, only_spaces, first_diff in changed:
        what = "whitespace only" if only_spaces else (
            f"paragraphs {n_old} -> {n_new}" if n_old != n_new else f"text differs from paragraph {first_diff}")
        print(f"  {doc_id}: {what}")
    if not removed and not changed:
        print("  none: the refresh only adds documents")
    raise SystemExit(1 if removed or changed else 0)


if __name__ == "__main__":
    main()
