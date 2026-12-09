"""Retrieval evaluation on the dev set: one row per arm, tables per stratum, latency.

    python -m rag.eval_retrieval --arms dense,bm25                  # rag/dev_questions.jsonl -> rag/results/
    python -m rag.eval_retrieval --arms dense,bm25 --provisional    # before the hand check: generated items

An arm is a retrieval pipeline registered in ARMS: question -> ranked passages (P4: dense, bm25; P5 adds
fusion and reranking, P6 query understanding). Metrics (rag/metrics.py) cover the answerable items at
paragraph level: hit@1, hit@5, recall@5, recall@10, MRR@10, graded nDCG@10, doc_hit@5 (the passation's
"right document among the 5 passages") and, for comparisons, both_meetings@5. Each arm is compared with
the first by a paired bootstrap over the same questions. Paragraphs an arm puts in its top 10 that were
never judged are first graded by the same cached judge (--no-judge skips this), so every arm is scored
against one gold. Latency is per question, p50 / p95, with torch on EVAL_THREADS threads like the Space.
"""
from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from rag import config, metrics
from rag.retrieve import Hit, SearchIndex, bm25_search, dense_search, load_index

ARMS: dict[str, Callable[[SearchIndex, str], list[Hit]]] = {
    "dense": lambda index, q: dense_search(index, q, config.EVAL_CANDIDATES),
    "bm25": lambda index, q: bm25_search(index, q, config.EVAL_CANDIDATES),
}
BOOTSTRAP_METRICS = ("hit@5", "recall@10", "ndcg@10")
STRATA = ("kind", "qtype", "origin", "bank", "copies_source")


def load_dev(provisional: bool) -> list[dict]:
    if provisional:
        from rag.dev_merge import merge

        with (config.DEV_DIR / "items.jsonl").open(encoding="utf-8") as f:
            return merge([json.loads(line) for line in f], {})["records"]
    with config.DEV_QUESTIONS_FILE.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def run_arm(index: SearchIndex, arm: str, items: list[dict]) -> dict[str, dict]:
    search = ARMS[arm]
    search(index, "warm-up query about inflation")          # first call pays for lazy initialisation
    runs = {}
    for item in items:
        start = time.perf_counter()
        hits = search(index, item["question"])
        runs[item["item_id"]] = {"rows": [h.row for h in hits], "seconds": time.perf_counter() - start,
                                 "top_score": hits[0].score if hits else None}
    return runs


def keys_of(index: SearchIndex, rows: list[int]) -> list[metrics.Key]:
    p = index.passages
    return metrics.dedupe([(p.at[r, "doc_id"], int(p.at[r, "paragraph"])) for r in rows])


def unjudged(index: SearchIndex, item: dict, rows: list[int], k: int = 10) -> list[int]:
    judged = {(g["doc_id"], g["paragraph"]) for g in item["grades"] + item["gold"]}
    p = index.passages
    return [r for r in rows[:k] if (p.at[r, "doc_id"], int(p.at[r, "paragraph"])) not in judged]


def judge_missing(index: SearchIndex, items: list[dict], runs: dict[str, dict]) -> int:
    """Grade every unjudged top-10 paragraph of every arm (cached); returns how many pairs were graded."""
    from rag.judge import judge_pairs
    from rag.llm_cache import LLMCache

    by_id = {i["item_id"]: i for i in items}
    pairs = sorted({(item_id, row) for arm_runs in runs.values() for item_id, run in arm_runs.items()
                    if by_id[item_id]["answerable"] for row in unjudged(index, by_id[item_id], run["rows"])})
    if not pairs:
        return 0
    cache = LLMCache(config.LLM_CACHE_FILE, config.OFFLINE_LLM_ROLE)
    grades = judge_pairs(cache, index, [(by_id[item_id]["question"], row) for item_id, row in pairs])
    p = index.passages
    for (item_id, row), grade in zip(pairs, grades):
        if grade is not None:
            by_id[item_id]["grades"].append({"doc_id": p.at[row, "doc_id"], "paragraph": int(p.at[row, "paragraph"]),
                                             "grade": grade})
    return len(pairs)


def item_metrics(index: SearchIndex, item: dict, rows: list[int]) -> dict:
    gains: dict[metrics.Key, int] = {}
    for g in item["grades"]:
        key = (g["doc_id"], g["paragraph"])
        gains[key] = max(gains.get(key, 0), g["grade"])
    gold = {(g["doc_id"], g["paragraph"]) for g in item["gold"]} | {k for k, g in gains.items() if g == 2}
    gains.update({key: 2 for key in gold})
    keys, p = keys_of(index, rows), index.passages
    out = {"hit@1": metrics.hit_at_k(keys, gold, 1), "hit@5": metrics.hit_at_k(keys, gold, 5),
           "recall@5": metrics.recall_at_k(keys, gold, 5), "recall@10": metrics.recall_at_k(keys, gold, 10),
           "mrr@10": metrics.mrr_at_k(keys, gold, 10), "ndcg@10": metrics.ndcg_at_k(keys, gains, 10),
           "doc_hit@5": metrics.hit_at_k([p.at[r, "doc_id"] for r in rows[:5]], {d for d, _ in gold}, 5)}
    if item["kind"] == "comparison":
        found = [p.at[r, "meeting_date"] for r in rows[:5] if (p.at[r, "doc_id"], int(p.at[r, "paragraph"])) in gold]
        out["both_meetings@5"] = metrics.all_found_at_k(found, set(item["meetings"]), 5)
    return out


def summarize(table: pd.DataFrame, arms: list[str], latency: dict[str, list[float]]) -> pd.DataFrame:
    names = [c for c in table.columns if "@" in c]
    rows = []
    for arm in arms:
        part = table[table["arm"] == arm]
        row = {"arm": arm, "n": len(part)} | {m: round(part[m].mean(), 3) for m in names}
        row |= {"p50_s": round(float(np.percentile(latency[arm], 50)), 3),
                "p95_s": round(float(np.percentile(latency[arm], 95)), 3)}
        if arm != arms[0]:
            base = table[table["arm"] == arms[0]].set_index("item_id")
            mine = part.set_index("item_id").loc[base.index]
            for m in BOOTSTRAP_METRICS:
                diff, low, high = metrics.paired_bootstrap(base[m].tolist(), mine[m].tolist())
                row[f"{m} vs {arms[0]}"] = f"{diff:+.3f} [{low:+.3f}, {high:+.3f}]"
        rows.append(row)
    return pd.DataFrame(rows)


def strata_table(table: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for stratum in STRATA:
        groups = table.groupby(["arm", stratum])
        part = groups[list(BOOTSTRAP_METRICS)].mean().round(3)
        part["n"] = groups.size()
        parts.append(part.reset_index().rename(columns={stratum: "value"}).assign(stratum=stratum))
    return pd.concat(parts)[["stratum", "value", "arm", "n", *BOOTSTRAP_METRICS]]


def markdown(df: pd.DataFrame) -> str:
    def cell(value) -> str:
        return "" if isinstance(value, float) and np.isnan(value) else str(value)

    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    return "\n".join(lines + ["| " + " | ".join(map(cell, row)) + " |" for row in df.itertuples(index=False)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arms", default=",".join(ARMS), help=f"comma-separated, first = baseline ({', '.join(ARMS)})")
    parser.add_argument("--provisional", action="store_true", help="evaluate rag/dev/items.jsonl before the hand check")
    parser.add_argument("--no-judge", action="store_true", help="count unjudged paragraphs as not relevant")
    args = parser.parse_args()
    arms = args.arms.split(",")
    unknown = [a for a in arms if a not in ARMS]
    if unknown:
        parser.error(f"unknown arm(s) {unknown}; known: {list(ARMS)}")

    import torch

    torch.set_num_threads(config.EVAL_THREADS)
    index, items = load_index(), load_dev(args.provisional)
    runs = {arm: run_arm(index, arm, items) for arm in arms}
    answerable = [i for i in items if i["answerable"]]
    unjudged_share = {arm: round(sum(len(unjudged(index, i, runs[arm][i["item_id"]]["rows"])) for i in answerable)
                                 / (10 * len(answerable)), 3) for arm in arms}
    newly_judged = 0 if args.no_judge else judge_missing(index, items, runs)

    records = []
    for arm in arms:
        for item in answerable:
            run = runs[arm][item["item_id"]]
            records.append({"arm": arm, "item_id": item["item_id"]} | {s: item[s] for s in STRATA}
                           | item_metrics(index, item, run["rows"])
                           | {"top5": " ".join(index.passages.at[r, "passage_id"] for r in run["rows"][:5])})
    table = pd.DataFrame(records)
    summary = summarize(table, arms, {a: [r["seconds"] for r in runs[a].values()] for a in arms})
    summary["unjudged_top10_before"] = summary["arm"].map(unjudged_share)
    dev = "rag/dev/items.jsonl (provisional)" if args.provisional else "rag/dev_questions.jsonl"
    run_info = {"run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "dev": dev,
                "items": len(items), "answerable": len(answerable), "arms": arms, "newly_judged_pairs": newly_judged,
                "config": {k: getattr(config, k) for k in ("EMBED_MODEL", "EMBED_QUERY_PREFIX", "EVAL_THREADS",
                                                           "EVAL_CANDIDATES", "POOL_K", "POOL_MEETING_K")}}
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(config.RESULTS_DIR / "ablation.csv", index=False)
    table.to_csv(config.RESULTS_DIR / "retrieval_items.csv", index=False)
    (config.RESULTS_DIR / "ablation.md").write_text(
        f"# Retrieval ablation\n\n```json\n{json.dumps(run_info, indent=1)}\n```\n\n{markdown(summary)}\n\n"
        f"## By stratum\n\n{markdown(strata_table(table))}\n", encoding="utf-8")
    print(json.dumps(run_info | {"summary": summary.to_dict(orient="records")}, indent=1))


if __name__ == "__main__":
    main()
