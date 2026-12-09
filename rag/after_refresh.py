"""Everything Part B runs after Part A's corpus refresh, in order, stopping at the first failure.

    python -m rag.after_refresh --dry-run      # list the steps
    python -m rag.after_refresh --skip-test    # everything except the test run (rehearsal)
    python -m rag.after_refresh                # the real run; its last step is the single test run

1. rebuild the index (rag/index.faiss, rag/passages.parquet, rag/build_report.json)
2. check rag/questions.json: schema and gold hashes on the new paragraphs (counts only)
3. check the dev gold hashes on the new paragraphs
4. merge the hand check into rag/dev_questions.jsonl if both CSVs are filled (else: provisional dev set)
5. dev retrieval evaluation: ablation and reranker variants
6. latency benchmark
7. gate check on the tuning questions (reports; the threshold in config stays frozen)
8. python -m rag.eval_rag --test: answer() and the no-RAG baseline on the 20 test questions, once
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
    questions = pd.read_csv(config.DEV_DIR / "hand_check_questions.csv", encoding="utf-8-sig", dtype=str).fillna("")
    relevance = pd.read_csv(config.DEV_DIR / "hand_check_relevance.csv", encoding="utf-8-sig", dtype=str).fillna("")
    return bool((questions["decision"].str.strip() != "").all() and (relevance["relevant"].str.strip() != "").all())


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


def steps(skip_test: bool) -> list[tuple[str, list[str] | None]]:
    merged = hand_check_done()
    dev = [] if merged else ["--provisional"]
    merge = (("merge the hand check", PY + ["rag.dev_merge"]) if merged
             else ("hand check not filled: provisional dev set", None))
    out = [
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
        if args.dry_run:
            continue
        if name == "check the dev gold hashes":
            bad = dev_gold_mismatches()
            print(f"{bad} dev gold paragraph(s) changed")
            if bad:
                sys.exit("Stop: dev gold no longer matches the corpus; regenerate or remap before evaluating.")
            continue
        if command and subprocess.run(command, cwd=config.ROOT).returncode != 0:
            sys.exit(f"Stop: step {i} ({name}) failed.")
    if not args.dry_run:
        print("\nDone. To ship the index: git add -f rag/index.faiss rag/passages.parquet rag/build_report.json")


if __name__ == "__main__":
    main()
