"""Retrieval evaluation on the dev set: one row per arm, tables per stratum, latency.

    python -m rag.eval_retrieval --arms dense,bm25                  # rag/dev_questions.jsonl -> rag/results/
    python -m rag.eval_retrieval --arms dense,bm25 --provisional    # before the hand check: generated items

An arm is a retrieval pipeline registered in ARMS: question -> ranked passages (P4: dense, bm25; P5 adds
fusion and reranking, P6 query understanding). Metrics (rag/metrics.py) cover the answerable items at
paragraph level: hit@1, hit@5, recall@5, recall@10, MRR@10, graded nDCG@10, doc_hit@5 (the passation's
"right document among the 5 passages") and, for comparisons, both_meetings@5. Each arm is compared with
the arm before it by a paired bootstrap over the same questions. Paragraphs an arm puts in its top 10
that were never judged are first graded by the same cached judge (--no-judge skips this), so every arm
is scored against one gold. Latency is per question, p50 / p95, with torch on EVAL_THREADS threads like
the Space. Results are preliminary until the hand check is merged (the origin stratum separates them).
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from rag import config, metrics
from rag.retrieve import (Hit, SearchIndex, bm25_search, dense_search, hybrid_search, load_index, load_reranker,
                          rerank)

_VARIANT_RERANKERS: dict[tuple, object] = {}
_CALENDARS: dict[int, object] = {}
# Reranker variants inside answer()'s pipeline, named <model><passages>_<max tokens>[_int8], e.g. minilm15_128.
VARIANT = re.compile(r"^(" + "|".join(config.RERANKERS) + r")(\d+)_(\d+)(_int8)?$")


def variant_reranker(model: str, max_length: int, int8: bool):
    key = (model, max_length, int8)
    if key not in _VARIANT_RERANKERS:
        _VARIANT_RERANKERS[key] = load_reranker(max_length, model, int8)
    return _VARIANT_RERANKERS[key]


def with_filters(index: SearchIndex, q: str, use_rewrite: bool = False, periods: bool = True,
                 reranker=None, n: int | None = None, use_reranker: bool = True, forecast: bool | None = None,
                 next_meeting: bool | None = None) -> list[Hit]:
    """What answer() retrieves: Step A filters (bank "All"), [Step B rewrite], then hybrid search and
    reranking inside the filters. A question Step A refuses gets no passages: a false refusal is a miss."""
    from rag.query import Calendar, understand
    from rag.rag import retrieve
    from rag.rewrite import rewrite

    calendar = _CALENDARS.setdefault(id(index), Calendar.from_passages(index.passages))
    plan = understand(q, "All", calendar, periods, forecast, next_meeting)
    if plan.refusal:
        return []
    query = rewrite(q, timeout=30.0)[0] if use_rewrite else None    # no deadline here: quality, not latency
    return retrieve(index, q, plan, (query,) if query else (), reranker, n, use_reranker)


def rerank_variant(index: SearchIndex, q: str, top_n: int, max_length: int,
                   model: str = config.RERANK_MODEL) -> list[Hit]:
    """Reranking without filters, with another model or max_length than the configured one."""
    return rerank(index, q, hybrid_search(index, q, top_n), top_n, variant_reranker(model, max_length, False))


ARMS: dict[str, Callable[[SearchIndex, str], list[Hit]]] = {
    "dense": lambda index, q: dense_search(index, q, config.EVAL_CANDIDATES),
    "bm25": lambda index, q: bm25_search(index, q, config.EVAL_CANDIDATES),
    "rrf": lambda index, q: hybrid_search(index, q, config.EVAL_CANDIDATES),
    "rerank": lambda index, q: rerank(index, q, hybrid_search(index, q, config.RERANK_N), config.RERANK_N),
    "rerank20": lambda index, q: rerank(index, q, hybrid_search(index, q, 20), 20),
    "rerank_len512": lambda index, q: rerank_variant(index, q, config.RERANK_N, 512),
    "rerank20_len512": lambda index, q: rerank_variant(index, q, 20, 512),
    "filters": with_filters,
    "filters_rewrite": lambda index, q: with_filters(index, q, use_rewrite=True),
    "filters_noperiods": lambda index, q: with_filters(index, q, periods=False),
    "filters_norerank": lambda index, q: with_filters(index, q, use_reranker=False),
    # the two Step A rules of report 3a, each on its own and together (rag/results/step_a_rules.md)
    "filters_v1": lambda index, q: with_filters(index, q, forecast=False, next_meeting=False),
    "filters_forecast": lambda index, q: with_filters(index, q, forecast=True, next_meeting=False),
    "filters_next": lambda index, q: with_filters(index, q, forecast=False, next_meeting=True),
    "filters_both": lambda index, q: with_filters(index, q, forecast=True, next_meeting=True),
    "rerank_minilm": lambda index, q: rerank_variant(index, q, config.RERANK_N, config.RERANK_MAX_LENGTH,
                                                     config.FALLBACK_RERANK_MODEL),
}
NEEDS_RERANKER = {"rerank", "rerank20", "filters", "filters_rewrite", "filters_noperiods", "filters_norerank",
                  "filters_v1", "filters_forecast", "filters_next", "filters_both"}


def arm_function(name: str) -> Callable[[SearchIndex, str], list[Hit]]:
    if name in ARMS:
        return ARMS[name]
    model, n, max_length, int8 = VARIANT.match(name).groups()
    return lambda index, q: with_filters(index, q, reranker=variant_reranker(config.RERANKERS[model],
                                                                            int(max_length), bool(int8)), n=int(n))
BOOTSTRAP_METRICS = ("hit@5", "recall@10", "doc_hit@5", "ndcg@10")
CI_METRICS = ("hit@5", "recall@10", "doc_hit@5")
PRELIMINARY = " (PRELIMINARY: generated items only, before the hand check is merged)"
STRATA = ("kind", "qtype", "origin", "bank", "copies_source")


def load_dev(provisional: bool) -> list[dict]:
    if provisional:
        from rag.dev_merge import load_test_questions, merge

        with (config.DEV_DIR / "items.jsonl").open(encoding="utf-8") as f:
            result = merge([json.loads(line) for line in f], {}, load_test_questions())
        print(f"provisional dev set: {result['summary']}")
        items = result["records"]
    else:
        with config.DEV_QUESTIONS_FILE.open(encoding="utf-8") as f:
            items = [json.loads(line) for line in f]
    add_extra_judgments(items)
    return items


def add_extra_judgments(items: list[dict], path: Path = config.EXTRA_JUDGMENTS_FILE) -> int:
    """Judgments made by earlier evaluations (paragraphs outside the pool) join each item's grades, so every
    run scores against the same gold, which only grows. A judgment counts only for the exact question it was
    made for (an edited question needs new ones)."""
    if not path.exists():
        return 0
    by_id, added = {i["item_id"]: i for i in items}, 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            j = json.loads(line)
            item = by_id.get(j["item_id"])
            if item is not None and item["question"] == j["question"]:
                item["grades"].append({"doc_id": j["doc_id"], "paragraph": j["paragraph"], "grade": j["grade"]})
                added += 1
    return added


def run_arm(index: SearchIndex, arm: str, items: list[dict]) -> dict[str, dict]:
    search = arm_function(arm)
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


def judge_missing(index: SearchIndex, items: list[dict], runs: dict[str, dict],
                  path: Path = config.EXTRA_JUDGMENTS_FILE) -> dict:
    """Grade every unjudged top-10 paragraph of every arm with the cached judge and keep the grades in
    `path`. Returns how many pairs were graded and how many of them were new API calls."""
    from rag.judge import judge_pairs
    from rag.llm_cache import LLMCache, logged_cost

    by_id = {i["item_id"]: i for i in items}
    pairs = sorted({(item_id, row) for arm_runs in runs.values() for item_id, run in arm_runs.items()
                    if by_id[item_id]["answerable"] for row in unjudged(index, by_id[item_id], run["rows"])})
    if not pairs:
        return {"judged_outside_pool": 0, "judge_api_calls": 0}
    started = datetime.now(timezone.utc).replace(microsecond=0)
    cache = LLMCache(config.LLM_CACHE_FILE, config.OFFLINE_LLM_ROLE)
    grades = judge_pairs(cache, index, [(by_id[item_id]["question"], row) for item_id, row in pairs])
    p = index.passages
    with path.open("a", encoding="utf-8") as f:
        for (item_id, row), grade in zip(pairs, grades):
            if grade is None:
                continue
            judgment = {"doc_id": p.at[row, "doc_id"], "paragraph": int(p.at[row, "paragraph"]), "grade": grade}
            by_id[item_id]["grades"].append(judgment)
            f.write(json.dumps({"item_id": item_id, "question": by_id[item_id]["question"]} | judgment) + "\n")
    return {"judged_outside_pool": len(pairs), "judge_api_calls": logged_cost(started, cache.role)["calls"]}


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


def summarize(table: pd.DataFrame, arms: list[str], latency: dict[str, list[float]],
              compare_to: str | None = None) -> pd.DataFrame:
    """One row per arm. Each arm is compared with the arm before it (each ablation row adds one component),
    or with `compare_to` for variants of one arm: mean difference over the same questions with its 95%
    paired-bootstrap interval."""
    names = [c for c in table.columns if "@" in c]
    rows = []
    for i, arm in enumerate(arms):
        part = table[table["arm"] == arm]
        row = {"arm": arm, "n": len(part)} | {m: round(part[m].mean(), 3) for m in names}
        for m in CI_METRICS:
            _, low, high = metrics.paired_bootstrap([0.0] * len(part), part[m].tolist())
            row[f"{m} 95% CI"] = f"[{low:.3f}, {high:.3f}]"
        row |= {"p50_s": round(float(np.percentile(latency[arm], 50)), 3),
                "p95_s": round(float(np.percentile(latency[arm], 95)), 3)}
        other = compare_to or (arms[i - 1] if i > 0 else None)
        if other and other != arm:
            base = table[table["arm"] == other].set_index("item_id")
            mine = part.set_index("item_id").loc[base.index]
            row["compared_with"] = other
            for m in BOOTSTRAP_METRICS:
                diff, low, high = metrics.paired_bootstrap(base[m].tolist(), mine[m].tolist())
                row[f"Δ{m}"] = f"{diff:+.3f} [{low:+.3f}, {high:+.3f}]"
        rows.append(row)
    return pd.DataFrame(rows)


def comparison_table(table: pd.DataFrame, pairs: list[tuple[str, str]], by: str | None = None) -> pd.DataFrame:
    """Paired-bootstrap differences (arm - compared_with) on BOOTSTRAP_METRICS, overall or per value of `by`."""
    rows = []
    for arm, other in pairs:
        both = table[table["arm"].isin([arm, other])]
        for value, part in (both.groupby(by) if by else [(None, both)]):
            base = part[part["arm"] == other].set_index("item_id")
            mine = part[part["arm"] == arm].set_index("item_id").loc[base.index]
            row = {"arm": arm, "compared_with": other} | ({by: value} if by else {}) | {"n": len(base)}
            for m in BOOTSTRAP_METRICS:
                diff, low, high = metrics.paired_bootstrap(base[m].tolist(), mine[m].tolist())
                row[f"Δ{m}"] = f"{diff:+.3f} [{low:+.3f}, {high:+.3f}]"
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


def extra_tables(table: pd.DataFrame, arms: list[str]) -> str:
    """Every arm against the first one, and rerank vs rrf per question type when both ran."""
    out = ""
    if len(arms) > 2:
        against_first = comparison_table(table, [(arm, arms[0]) for arm in arms[1:]])
        out += f"## Every arm against {arms[0]}\n\n{markdown(against_first)}\n\n"
    if {"rerank", "rrf"} <= set(arms):
        per_type = comparison_table(table, [("rerank", "rrf")], "qtype")
        out += f"## rerank vs rrf per question type\n\n{markdown(per_type)}\n\n"
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arms", default=",".join(ARMS), help=f"comma-separated, each compared with the one "
                        f"before it ({', '.join(ARMS)})")
    parser.add_argument("--provisional", action="store_true", help="evaluate rag/dev/items.jsonl before the hand check")
    parser.add_argument("--no-judge", action="store_true", help="count unjudged paragraphs as not relevant")
    parser.add_argument("--compare-to", help="compare every arm with this one instead of the one before it")
    parser.add_argument("--tag", default="ablation", help="output names: rag/results/<tag>.csv, .md, _items.csv")
    args = parser.parse_args()
    arms = args.arms.split(",")
    unknown = [a for a in arms if a not in ARMS and not VARIANT.match(a)]
    if unknown or (args.compare_to and args.compare_to not in arms):
        parser.error(f"unknown arm(s) {unknown or [args.compare_to]}; known: {list(ARMS)} or "
                     f"<{'|'.join(config.RERANKERS)}><passages>_<max tokens>[_int8]")

    import torch

    torch.set_num_threads(config.EVAL_THREADS)
    index, items = load_index(with_reranker=bool(NEEDS_RERANKER & set(arms))), load_dev(args.provisional)
    runs = {arm: run_arm(index, arm, items) for arm in arms}
    answerable = [i for i in items if i["answerable"]]
    unjudged_share = {arm: round(sum(len(unjudged(index, i, runs[arm][i["item_id"]]["rows"])) for i in answerable)
                                 / (10 * len(answerable)), 3) for arm in arms}
    judging = {"judged_outside_pool": 0, "judge_api_calls": 0} if args.no_judge else judge_missing(index, items, runs)

    records = []
    for arm in arms:
        for item in answerable:
            run = runs[arm][item["item_id"]]
            records.append({"arm": arm, "item_id": item["item_id"]} | {s: item[s] for s in STRATA}
                           | item_metrics(index, item, run["rows"])
                           | {"top5": " ".join(index.passages.at[r, "passage_id"] for r in run["rows"][:5])})
    table = pd.DataFrame(records)
    summary = summarize(table, arms, {a: [r["seconds"] for r in runs[a].values()] for a in arms}, args.compare_to)
    summary["unjudged_top10_before"] = summary["arm"].map(unjudged_share)
    dev = "rag/dev/items.jsonl (provisional)" if args.provisional else "rag/dev_questions.jsonl"
    run_info = {"run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "dev": dev,
                "items": len(items), "answerable": len(answerable), "arms": arms, **judging,
                "config": {k: getattr(config, k) for k in ("EMBED_MODEL", "EMBED_QUERY_PREFIX", "EVAL_THREADS",
                                                           "EVAL_CANDIDATES", "POOL_K", "POOL_MEETING_K", "RRF_K",
                                                           "HYBRID_CANDIDATES", "RERANK_MODEL", "RERANK_N",
                                                           "RERANK_MAX_LENGTH")}}
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(config.RESULTS_DIR / f"{args.tag}.csv", index=False)
    table.to_csv(config.RESULTS_DIR / f"{args.tag}_items.csv", index=False)
    title = f"Retrieval evaluation: {args.tag}{PRELIMINARY if args.provisional else ''}"
    (config.RESULTS_DIR / f"{args.tag}.md").write_text(
        f"# {title}\n\n```json\n{json.dumps(run_info, indent=1)}\n```\n\n{markdown(summary)}\n\n"
        f"{extra_tables(table, arms)}## By stratum\n\n{markdown(strata_table(table))}\n", encoding="utf-8")
    print(json.dumps(run_info | {"summary": summary.to_dict(orient="records")}, indent=1))


if __name__ == "__main__":
    main()
