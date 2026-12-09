"""The single test run of the RAG and its no-RAG baseline (passation 5.4). Guarded: it runs once.

    python -m rag.eval_rag --test

Runs answer() on the 20 test questions (set "test" of rag/questions.json) and the same LLM without
passages, then writes:
- rag/results_test.json: every answer with its citations, refusal, error, seconds and trace, the automatic
  metrics (retrieval hit@5 on gold documents and on gold paragraphs, correct and false refusals, errors,
  latency, Wilson intervals), the git commit and the configuration;
- rag/grading/grading_sheet.csv: one row per question and system for the two graders (rag/grading/rubric.md).
It refuses to run if rag/results_test.json exists or a .py file has uncommitted changes, and it prints the
automatic metrics only, never a question or an answer: Part B does not read the test set.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from rag import config, metrics, prompts


def test_questions() -> list[dict]:
    return [q for q in json.loads(config.QUESTIONS_FILE.read_text(encoding="utf-8")) if q["set"] == "test"]


def guard() -> str:
    """Commit hash to record; exits if the test already ran or the code is not committed."""
    if config.TEST_RESULTS_FILE.exists():
        sys.exit(f"{config.TEST_RESULTS_FILE} exists: the test set is evaluated once. Not running again.")
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "*.py"], cwd=config.ROOT, capture_output=True,
                           text=True).stdout.strip()
    if dirty:
        sys.exit("Commit the code before the test run (uncommitted .py changes):\n" + dirty)
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=config.ROOT, capture_output=True, text=True).stdout.strip()


def run_systems(questions: list[dict], answer_debug: Callable, baseline: Callable) -> list[dict]:
    records = []
    for q in questions:
        start = time.perf_counter()
        trace = answer_debug(q["question"], q["bank"])
        rag_seconds = time.perf_counter() - start
        start = time.perf_counter()
        try:
            no_rag, no_rag_error = baseline(q["question"], q["bank"]), None
        except Exception as error:   # recorded, graded as wrong
            no_rag, no_rag_error = "", f"{type(error).__name__}: {error}"
        records.append({"id": q["id"], "rag": trace["result"] | {"seconds": round(rag_seconds, 2)},
                        "trace": {k: trace.get(k) for k in ("plan", "retrieved", "gate")},
                        "no_rag": {"answer": no_rag, "error": no_rag_error,
                                   "seconds": round(time.perf_counter() - start, 2)}})
    return records


def automatic_metrics(questions: list[dict], records: list[dict]) -> dict:
    by_id = {r["id"]: r["rag"] for r in records}
    answerable = [q for q in questions if q["answerable"]]
    unanswerable = [q for q in questions if not q["answerable"]]

    def hit(q: dict, key: Callable) -> bool:
        gold = {key(g) for g in q["gold_paragraphs"]}
        return not by_id[q["id"]]["refused"] and any(key(c) in gold for c in by_id[q["id"]]["citations"][:5])

    def rate(count: int, n: int) -> dict:
        low, high = metrics.wilson(count, n)
        return {"count": count, "n": n, "share": round(count / n, 3) if n else None,
                "wilson_95": [round(low, 3), round(high, 3)]}

    seconds = [r["rag"]["seconds"] for r in records]
    return {
        "retrieval_doc_hit@5": rate(sum(hit(q, lambda g: g["doc_id"]) for q in answerable), len(answerable)),
        "retrieval_paragraph_hit@5": rate(sum(hit(q, lambda g: (g["doc_id"], g["paragraph"])) for q in answerable),
                                          len(answerable)),
        "correct_refusals": rate(sum(by_id[q["id"]]["refused"] for q in unanswerable), len(unanswerable)),
        "false_refusals": rate(sum(by_id[q["id"]]["refused"] for q in answerable), len(answerable)),
        "errors": sum(r["rag"]["error"] is not None for r in records),
        "no_rag_errors": sum(r["no_rag"]["error"] is not None for r in records),
        "latency_s": {"p50": round(float(np.percentile(seconds, 50)), 2),
                      "p95": round(float(np.percentile(seconds, 95)), 2), "max": max(seconds)},
    }


def grading_sheet(questions: list[dict], records: list[dict]) -> pd.DataFrame:
    by_id = {r["id"]: r for r in records}
    rows = []
    for q in questions:
        r = by_id[q["id"]]
        cited = "\n\n".join(f"[{k}] {c['doc_id']} para {c['paragraph']} ({c['meeting_date']}): {c['text']}"
                            for k, c in enumerate(r["rag"]["citations"], 1))
        base = {"id": q["id"], "type": q["type"], "answerable": q["answerable"], "question": q["question"],
                "expected": q["expected"], "gold_doc_ids": " ".join(q["gold_doc_ids"])}
        for system, out, citations in (("rag", r["rag"], cited), ("no_rag", r["no_rag"], "")):
            rows.append(base | {"system": system, "answer": out["answer"], "refused": out.get("refused", False),
                                "error": out["error"] or "", "citations": citations,
                                "grader1_accuracy": "", "grader1_citations_ok": "", "grader2_accuracy": "",
                                "grader2_citations_ok": "", "comment": ""})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test", action="store_true", help="run the single test evaluation")
    args = parser.parse_args()
    if not args.test:
        parser.error("this command runs the one-time test evaluation; pass --test to confirm")
    commit = guard()

    import torch

    from common import llm
    from rag import rag

    torch.set_num_threads(config.EVAL_THREADS)
    questions = test_questions()
    cold = rag.warm_up()

    def baseline(question: str, bank: str) -> str:
        return llm.complete(prompts.baseline_prompt(question, bank), "answer", prompts.BASELINE_SYSTEM,
                            config.ANSWER_MAX_TOKENS)

    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    records = run_systems(questions, rag.answer_debug, baseline)
    auto = automatic_metrics(questions, records)
    result = {"run_at": started, "git_commit": commit, "questions": len(questions), "cold_start_s": cold,
              "automatic_metrics": auto,
              "prompt_versions": {"answer": prompts.ANSWER_PROMPT_VERSION, "baseline": prompts.BASELINE_PROMPT_VERSION},
              "config": {k: getattr(config, k) for k in ("EMBED_MODEL", "RERANK_MODEL", "RERANK_N", "RERANK_MAX_LENGTH",
                                                         "RRF_K", "HYBRID_CANDIDATES", "GATE_THRESHOLD",
                                                         "ANSWER_TOP_K", "ANSWER_DEADLINE_S", "ANSWER_MAX_TOKENS")},
              "records": records}
    config.TEST_RESULTS_FILE.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    config.GRADING_SHEET_FILE.parent.mkdir(parents=True, exist_ok=True)
    grading_sheet(questions, records).to_csv(config.GRADING_SHEET_FILE, index=False, encoding="utf-8-sig")
    print(json.dumps({"written": [str(config.TEST_RESULTS_FILE.relative_to(config.ROOT)),
                                  str(config.GRADING_SHEET_FILE.relative_to(config.ROOT))],
                      "automatic_metrics": auto}, indent=1))


if __name__ == "__main__":
    main()
