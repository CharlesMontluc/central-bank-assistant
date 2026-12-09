"""Everything Part B runs after Part A's corpus refresh, in order, stopping at the first failure.

    python -m rag.after_refresh --dry-run      # run the two read-only checks, list the other steps
    python -m rag.after_refresh --skip-test    # everything except the test run (rehearsal)
    python -m rag.after_refresh                # the real run; its last step is the single test run

1. compare the refreshed data/documents.jsonl with the current index: documents per bank/type before and
   after; stop before rebuilding if a document of the index is missing (a failed download or listing page)
2. rebuild the index (rag/index.faiss, rag/passages.parquet, rag/build_report.json)
3. check rag/questions.json: schema and gold hashes on the new paragraphs (counts only)
4. check the dev gold hashes on the new paragraphs
5. merge the hand check into rag/dev_questions.jsonl if the decisions are filled (else: provisional dev set)
6. dev retrieval evaluation: ablation, Step A rules, reranker options
7. latency benchmark
8. gate check on the tuning questions (reports; the threshold in config stays frozen)
9. python -m rag.eval_rag --test: answer() and the no-RAG baseline on the 20 test questions, once
Prints counts and metrics only; the test questions and answers stay in rag/results_test.json.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys

import pandas as pd

from rag import config, corpus

PY = [sys.executable, "-m"]


def hand_check_done() -> bool:
    """The question decisions are what the merge needs; the blind relevance pairs only feed the judge check."""
    questions = pd.read_csv(config.DEV_DIR / "hand_check_questions.csv", encoding="utf-8-sig", dtype=str).fillna("")
    return bool((questions["decision"].str.strip() != "").all())


def dev_gold_mismatches() -> int:
    """Dev gold paragraphs whose text changed or vanished in the rebuilt corpus."""
    paragraphs = {(d.doc_id, n): text for d in corpus.load_documents() for n, text in d.paragraphs}
    bad = 0
    with (config.DEV_DIR / "items.jsonl").open(encoding="utf-8") as f:
        for line in f:
            for g in json.loads(line)["gold"]:
                text = paragraphs.get((g["doc_id"], g["paragraph"]))
                bad += text is None or corpus.text_hash(text) != g["hash"]
    return bad


def index_documents() -> pd.DataFrame | None:
    """One row per document of the current index (doc_id, bank, doc_type); None before the first build."""
    path = config.INDEX_DIR / config.PASSAGES_FILE
    if not path.exists():
        return None
    return pd.read_parquet(path, columns=["doc_id", "bank", "doc_type"]).drop_duplicates("doc_id")


def corpus_documents() -> pd.DataFrame:
    """One row per document of data/documents.jsonl (doc_id, bank, doc_type)."""
    return pd.DataFrame([(d.doc_id, d.bank, d.doc_type) for d in corpus.load_documents()],
                        columns=["doc_id", "bank", "doc_type"])


def compare_documents(old: pd.DataFrame, new: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Documents per bank/type before and after (with a total row), old doc_ids missing from the new corpus,
    and new doc_ids."""
    def per_type(docs: pd.DataFrame) -> pd.Series:
        return docs.groupby(docs["bank"] + "/" + docs["doc_type"]).size()

    table = pd.DataFrame({"before": per_type(old), "after": per_type(new)}).fillna(0).astype(int)
    table.loc["total"] = table.sum()
    table["change"] = table["after"] - table["before"]
    return table, sorted(set(old["doc_id"]) - set(new["doc_id"])), sorted(set(new["doc_id"]) - set(old["doc_id"]))


def check_documents() -> None:
    old = index_documents()
    if old is None:
        print("no index yet: nothing to compare")
        return
    table, missing, added = compare_documents(old, corpus_documents())
    print("documents per bank/type (before: the current index; after: data/documents.jsonl)")
    print(table.to_string())
    print(f"new documents: {', '.join(added) or 'none'}")
    if missing:
        sys.exit(f"Stop: {len(missing)} document(s) of the current index are missing from the new corpus: "
                 f"{', '.join(missing)}. The index was not rebuilt; check Part A's refresh first.")


def check_dev_gold() -> None:
    bad = dev_gold_mismatches()
    print(f"{bad} dev gold paragraph(s) changed")
    if bad:
        sys.exit("Stop: dev gold no longer matches the corpus; regenerate or remap before evaluating.")


# Read-only steps run in this process (also with --dry-run); the others are commands.
CHECKS = {"compare the new corpus with the current index": check_documents,
          "check the dev gold hashes": check_dev_gold}


def steps(skip_test: bool) -> list[tuple[str, list[str] | None]]:
    merged = hand_check_done()
    dev = [] if merged else ["--provisional"]
    merge = (("merge the hand check", PY + ["rag.dev_merge"]) if merged
             else ("hand check not filled: provisional dev set", None))
    out = [
        ("compare the new corpus with the current index", None),
        ("rebuild the index", PY + ["rag.build_index"]),
        ("check the 30 questions", PY + ["rag.check_questions"]),
        ("check the dev gold hashes", None),
        merge,
        ("dev ablation", PY + ["rag.eval_retrieval", "--arms",
                               "dense,bm25,rrf,rerank,filters_v1,filters,filters_rewrite", *dev]),
        ("Step A rules: decisions on dev + tuning", PY + ["rag.audit_rules", *dev]),
        ("Step A rules: retrieval", PY + ["rag.eval_retrieval", "--arms", "filters_v1,filters_next,filters_both",
                                          "--compare-to", "filters_v1", "--tag", "step_a_rules", *dev]),
        ("reranker options", PY + ["rag.eval_retrieval", "--arms", "filters,bge30_256,minilm10_256,filters_norerank",
                                   "--compare-to", "filters", "--tag", "reranker_check", *dev]),
        ("latency", PY + ["rag.bench_latency", *dev]),
        ("gate check on the tuning questions", PY + ["rag.tune_gate", "--with-llm", *dev]),
    ]
    if not skip_test:
        out.append(("THE SINGLE TEST RUN", PY + ["rag.eval_rag", "--test"]))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-test", action="store_true")
    args = parser.parse_args()
    plan = steps(args.skip_test)
    for i, (name, command) in enumerate(plan, 1):
        print(f"\n=== {i}/{len(plan)} {name}" + (f": {' '.join(command[2:])}" if command else ""), flush=True)
        if name in CHECKS:
            CHECKS[name]()
            continue
        if args.dry_run:
            continue
        if command and subprocess.run(command, cwd=config.ROOT).returncode != 0:
            sys.exit(f"Stop: step {i} ({name}) failed.")
    if not args.dry_run:
        print("\nDone. To ship the index: git add -f rag/index.faiss rag/passages.parquet rag/build_report.json")


if __name__ == "__main__":
    main()
