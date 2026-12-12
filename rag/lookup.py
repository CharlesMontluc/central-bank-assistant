"""Find paragraph ids by keyword, to fill `gold_paragraphs` in rag/questions.json by hand.

    python -m rag.lookup stablecoin                          # indexed passages containing every term
    python -m rag.lookup "digital euro" --bank ecb --year 2026
    python -m rag.lookup --show ecb_statement_20261029 3     # full paragraph + hash for the gold entry

Searches the cleaned passages (what the RAG can retrieve), so a paragraph dropped at build time is never
proposed as gold. Needs rag/passages.parquet: run `python -m rag.build_index` first.
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from rag import config, corpus


def search(passages: pd.DataFrame, terms: list[str], bank: str | None = None, doc_type: str | None = None,
           year: int | None = None, limit: int = 30) -> pd.DataFrame:
    """Passages whose text contains every term (case-insensitive), most recent meeting first."""
    mask = pd.Series(True, index=passages.index)
    for term in terms:
        mask &= passages["text"].str.contains(term, case=False, regex=False)
    if bank:
        mask &= passages["bank"] == bank.lower()
    if doc_type:
        mask &= passages["doc_type"] == doc_type
    if year:
        mask &= passages["meeting_date"].str.startswith(str(year))
    hits = passages[mask].sort_values(["meeting_date", "doc_id", "paragraph", "chunk"],
                                      ascending=[False, True, True, True])
    return hits.head(limit)


def snippet(text: str, term: str, width: int = 160) -> str:
    at = max(0, text.lower().find(term.lower()) - width // 3)
    return ("…" if at else "") + text[at:at + width] + ("…" if at + width < len(text) else "")


def show(doc_id: str, n: int) -> str:
    """Full paragraph from documents.jsonl, with its hash and whether it was kept in the index."""
    docs = {doc.doc_id: doc for doc in corpus.load_documents()}
    if doc_id not in docs:
        return f"unknown doc_id {doc_id!r}"
    doc = docs[doc_id]
    text = dict(doc.paragraphs).get(n)
    if text is None:
        return f"{doc_id} has paragraphs 1..{len(doc.paragraphs)}"
    passages = pd.read_parquet(config.INDEX_DIR / config.PASSAGES_FILE, columns=["doc_id", "paragraph"])
    indexed = ((passages["doc_id"] == doc_id) & (passages["paragraph"] == n)).any()
    return (f"{doc.title}  (meeting_date {doc.meeting_date}, published {doc.date})\n{doc.url}\n"
            f'gold entry: {{"doc_id": "{doc_id}", "paragraph": {n}, "hash": "{corpus.text_hash(text)}"}}'
            f"{'' if indexed else '   WARNING: dropped at build time, not retrievable'}\n\n{text}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("terms", nargs="*", help="every term must appear in the passage")
    parser.add_argument("--bank", choices=["fed", "ecb"])
    parser.add_argument("--type", dest="doc_type", choices=["statement", "minutes", "account"])
    parser.add_argument("--year", type=int, help="meeting year")
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--show", nargs=2, metavar=("DOC_ID", "PARAGRAPH"))
    args = parser.parse_args()

    if args.show:
        print(show(args.show[0], int(args.show[1])))
        return
    if not args.terms:
        parser.error("give search terms or --show DOC_ID PARAGRAPH")
    path = config.INDEX_DIR / config.PASSAGES_FILE
    if not path.exists():
        sys.exit(f"{path} not found: run `python -m rag.build_index` first")
    hits = search(pd.read_parquet(path), args.terms, args.bank, args.doc_type, args.year, args.limit)
    for row in hits.itertuples():
        print(f"{row.doc_id} §{row.paragraph}  {row.meeting_date}  {row.title}")
        print(f"    {snippet(row.text, args.terms[0])}")
    print(f"{len(hits)} passage(s) shown")


if __name__ == "__main__":
    main()
