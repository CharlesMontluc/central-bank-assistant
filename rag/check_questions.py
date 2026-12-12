"""Check the RAG evaluation questions without showing any of them (Part B never reads the test set).

    python -m rag.check_questions                              # rag/questions.json
    python -m rag.check_questions rag/questions_template.json

Prints counts, and errors by id and field only, never a question or an expected answer. Checks the
schema (passation 5.3 plus type and gold_paragraphs), 20 test + 10 tuning, the five trap types in the test
set, and that every gold paragraph exists in data/documents.jsonl with the same hash and is indexed.
Exit status 1 while an error or an empty slot remains.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from rag import config, corpus

QUESTIONS_PATH = config.INDEX_DIR / "questions.json"
ANSWERABLE_TYPES = ("fact", "number", "comparison", "vague")
TRAP_TYPES = ("forecast", "absent_topic", "other_bank", "advice", "after_corpus")
FIELDS = ("id", "set", "bank", "type", "question", "answerable", "expected", "gold_doc_ids", "gold_paragraphs")
EXPECTED_COUNTS = {"test": 20, "tuning": 10}


def check(entries: list[dict], docs: dict[str, corpus.Document], indexed: set[tuple[str, int]]) -> dict:
    """Errors (by id and field) and counts; pure, so it can be tested on synthetic entries."""
    errors, empty = [], []
    ids = Counter(e.get("id") for e in entries)
    errors += [f"{i}: duplicate id" for i, n in ids.items() if n > 1]
    for set_name, n in EXPECTED_COUNTS.items():
        found = sum(e.get("set") == set_name for e in entries)
        if found != n:
            errors.append(f"{found} '{set_name}' slots, the passation asks for {n}")
    for e in entries:
        eid = e.get("id", "?")
        missing = [f for f in FIELDS if f not in e]
        if missing:
            errors.append(f"{eid}: missing field(s) {', '.join(missing)}")
            continue
        if not str(e["question"]).strip():
            empty.append(eid)
            continue
        errors += [f"{eid}: {msg}" for msg in entry_errors(e, docs, indexed)]
    filled = [e for e in entries if all(f in e for f in FIELDS) and str(e["question"]).strip()]
    test = [e for e in filled if e["set"] == "test"]
    traps = Counter(e["type"] for e in test if e["answerable"] is False)
    if len(test) == EXPECTED_COUNTS["test"]:
        errors += [f"test set has no '{t}' trap" for t in TRAP_TYPES if traps[t] == 0]
        if sum(traps.values()) != 5:
            errors.append(f"test set has {sum(traps.values())} unanswerable questions, the passation asks for 5")
    return {"errors": errors, "empty_slots": empty, "counts": counts(filled, docs)}


def entry_errors(e: dict, docs: dict[str, corpus.Document], indexed: set[tuple[str, int]]) -> list[str]:
    out = []
    if e["set"] not in EXPECTED_COUNTS:
        out.append("set must be 'test' or 'tuning'")
    if e["bank"] not in ("Fed", "ECB", "All"):
        out.append("bank must be 'Fed', 'ECB' or 'All' (the filter passed to answer())")
    if not isinstance(e["answerable"], bool):
        out.append("answerable must be true or false")
    elif e["answerable"] and e["type"] not in ANSWERABLE_TYPES:
        out.append(f"type of an answerable question must be one of {', '.join(ANSWERABLE_TYPES)}")
    elif not e["answerable"] and e["type"] not in TRAP_TYPES:
        out.append(f"type of an unanswerable question must be one of {', '.join(TRAP_TYPES)}")
    if not str(e["expected"]).strip():
        out.append("expected is empty")
    gold = e["gold_paragraphs"]
    if e["answerable"] is True and not gold:
        out.append("answerable but gold_paragraphs is empty")
    if e["answerable"] is False and (gold or e["gold_doc_ids"]):
        out.append("unanswerable but has gold")
    for g in gold:
        doc = docs.get(g.get("doc_id"))
        text = dict(doc.paragraphs).get(g.get("paragraph")) if doc else None
        if text is None:
            out.append(f"gold {g.get('doc_id')} paragraph {g.get('paragraph')} does not exist")
        elif corpus.text_hash(text) != g.get("hash"):
            out.append(f"gold {g['doc_id']} paragraph {g['paragraph']}: hash differs (paragraph renumbered or edited)")
        elif (g["doc_id"], g["paragraph"]) not in indexed:
            out.append(f"gold {g['doc_id']} paragraph {g['paragraph']} was dropped at build time, not retrievable")
    if sorted(set(e["gold_doc_ids"])) != sorted({g.get("doc_id") for g in gold}):
        out.append("gold_doc_ids must list exactly the documents of gold_paragraphs")
    if e["type"] == "comparison" and len({docs[g["doc_id"]].meeting_date for g in gold if g.get("doc_id") in docs}) < 2:
        out.append("comparison needs gold paragraphs from two meetings")
    return out


def counts(filled: list[dict], docs: dict[str, corpus.Document]) -> dict:
    def gold_docs(e: dict) -> list[corpus.Document]:
        return [docs[d] for d in e.get("gold_doc_ids", []) if d in docs]

    out = {}
    for set_name in EXPECTED_COUNTS:
        rows = [e for e in filled if e.get("set") == set_name]
        out[set_name] = {
            "filled": len(rows),
            "answerable": sum(e.get("answerable") is True for e in rows),
            "type": dict(Counter(e.get("type") for e in rows)),
            "bank_filter": dict(Counter(e.get("bank") for e in rows)),
            "gold_bank": dict(Counter(bank for e in rows for bank in {d.bank for d in gold_docs(e)})),
            "gold_doc_type": dict(Counter(d.doc_type for e in rows for d in gold_docs(e))),
            "gold_meeting_year": dict(sorted(Counter(d.meeting_date[:4] for e in rows for d in gold_docs(e)).items())),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", nargs="?", type=Path, default=QUESTIONS_PATH)
    args = parser.parse_args()
    entries = json.loads(args.path.read_text(encoding="utf-8"))
    docs = {doc.doc_id: doc for doc in corpus.load_documents()}
    passages = pd.read_parquet(config.INDEX_DIR / config.PASSAGES_FILE, columns=["doc_id", "paragraph"])
    result = check(entries, docs, set(zip(passages["doc_id"], passages["paragraph"].astype(int))))
    print(json.dumps(result["counts"], indent=1))
    print(f"empty slots: {len(result['empty_slots'])} {result['empty_slots']}")
    for error in result["errors"]:
        print(f"ERROR {error}")
    print(f"{len(result['errors'])} error(s)")
    sys.exit(1 if result["errors"] or result["empty_slots"] else 0)


if __name__ == "__main__":
    main()
