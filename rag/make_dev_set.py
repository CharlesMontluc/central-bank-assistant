"""Generate the dev-set candidates and the hand-check CSVs.

    python -m rag.make_dev_set              # specs -> questions (LLM) -> pooled judgments (LLM) -> rag/dev/
    python -m rag.make_dev_set --limit 12   # small smoke run

Steps: rag/dev_sampling.py picks the source passages and traps (seed 42); the offline LLM writes one
question per spec; every question gets a judged pool (rag/judge.py); gold = the source paragraph(s) plus
every pooled paragraph graded 2. Items where the judge contradicts the generator are flagged for review.
Outputs in rag/dev/: items.jsonl, hand_check_questions.csv, hand_check_relevance.csv (blind pairs that
validate the judge) and generation_report.json (counts, cost). LLM outputs are cached in
rag/cache/llm_cache.jsonl: a re-run costs nothing and writes the same files.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import Counter
from datetime import datetime, timezone

import pandas as pd

from rag import config, corpus, prompts
from rag.dev_sampling import Spec, all_specs, hand_check_sample
from rag.judge import build_pool, judge_pairs
from rag.llm_cache import LLMCache, Request, logged_cost
from rag.retrieve import load_index

TRAP_NOTES = {"other_bank": "another central bank ({other_bank})", "forecast": "asks for a forecast",
              "advice": "asks for investment advice", "after_corpus": "meeting after the corpus ({month})",
              "no_meeting": "no meeting that month ({month})",
              "absent_detail": "asks for a detail absent from the source passage"}
WORDS_PER_MINUTE = 200       # hand-check time estimate: reading, plus 15 s per decision


def generation_request(spec: Spec, passages: pd.DataFrame) -> Request:
    rows = [passages.loc[r] for r in spec.rows]
    if spec.kind == "single":
        prompt = prompts.single_prompt(rows[0]["title"], rows[0]["text"], spec.qtype)
    elif spec.kind == "comparison":
        bank = "Federal Reserve" if spec.bank == "fed" else "European Central Bank"
        prompt = prompts.comparison_prompt(bank, rows[0]["title"], rows[0]["text"], rows[1]["title"], rows[1]["text"])
    else:
        source = {"title": rows[0]["title"], "text": rows[0]["text"]} if rows else {}
        prompt = prompts.unanswerable_prompt(spec.qtype, **spec.params, **source)
    return Request(prompt, prompts.DEV_SYSTEM, 300)


def parse_question(output: str | None) -> dict | None:
    """{"question", "answer"} from the generator's JSON reply; None if absent or invalid."""
    match = re.search(r"\{.*\}", output or "", re.DOTALL)
    try:
        data = json.loads(match.group(0)) if match else None
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("question"), str) or not data["question"].strip():
        return None
    return {"question": data["question"].strip(), "answer": str(data.get("answer") or "").strip()}


def copied_words(question: str, text: str, n: int = 5) -> bool:
    """True if the question repeats n consecutive words of the source (favours BM25; reported, not flagged:
    shorter repeats are mostly domain phrases such as "the stance of monetary policy")."""
    q, t = question.lower().split(), " ".join(text.lower().split())
    return any(" ".join(q[i:i + n]) in t for i in range(len(q) - n + 1))


def gold_refs(rows: list[int], passages: pd.DataFrame, paragraphs: dict[tuple[str, int], str]) -> list[dict]:
    refs = {}
    for row in rows:
        key = (passages.at[row, "doc_id"], int(passages.at[row, "paragraph"]))
        refs[key] = {"doc_id": key[0], "paragraph": key[1], "hash": corpus.text_hash(paragraphs[key])}
    return [refs[key] for key in sorted(refs)]


def finish_item(item: dict, spec: Spec, pool: list[tuple[int, int]], grades: list[int | None],
                passages: pd.DataFrame, paragraphs: dict) -> dict:
    """Attach the judged pool, the gold paragraphs and the review flags."""
    item["pool"] = [{"passage_id": passages.at[row, "passage_id"], "rank": rank, "grade": grade}
                    for (row, rank), grade in zip(pool, grades)]
    by_row = {row: grade for (row, _), grade in zip(pool, grades)}
    flags = [f"judge failed on {sum(g is None for g in grades)} passage(s)"] if None in grades else []
    if spec.kind == "unanswerable":
        item["gold"] = []
        answering = [passages.at[row, "passage_id"] for row, g in by_row.items() if g == 2 and row not in spec.rows]
        if spec.qtype == "absent_detail" and answering:
            flags.append(f"judge says answered by {', '.join(answering[:3])}")
    else:
        item["gold"] = gold_refs([row for row, g in by_row.items() if g == 2] + list(spec.rows), passages, paragraphs)
        flags += [f"judge grades source {passages.at[row, 'passage_id']} {by_row[row]}"
                  for row in spec.rows if by_row.get(row) != 2]
    item["copies_source"] = any(copied_words(item["question"], passages.at[row, "text"]) for row in spec.rows)
    if re.search(r"\b(passage|the text|this document)\b", item["question"], re.IGNORECASE):
        flags.append("refers to the passage")
    item["flags"] = flags
    return item


def blind_pairs(item: dict, n: int, sources: set[str]) -> list[str]:
    """passage_ids to show without the judge's grade: the best-ranked passage of the highest grade,
    then the best-ranked grade-0 passage (or the next one), so both judge classes are checked."""
    pool = [p for p in item["pool"] if p["passage_id"] not in sources and p["grade"] is not None]
    if not pool:
        return []
    first = min(pool, key=lambda p: (-p["grade"], p["rank"]))
    rest = sorted((p for p in pool if p is not first),
                  key=lambda p: (p["grade"] != 0 or first["grade"] == 0, p["rank"]))
    return [p["passage_id"] for p in [first, *rest][:n]]


def write_hand_check(items: list[dict], sample: set[str], passages: pd.DataFrame) -> dict:
    by_id = passages.set_index("passage_id")
    question_rows, pair_rows = [], []
    for item in items:
        if item["item_id"] not in sample and not item["flags"]:
            continue
        sources = [f"[{by_id.at[p, 'title']}]\n{by_id.at[p, 'text']}" for p in item["sources"]]
        question_rows.append({
            "item_id": item["item_id"], "why": "sample" if item["item_id"] in sample else "flagged",
            "kind": item["kind"], "qtype": item["qtype"], "bank": item["bank"], "question": item["question"],
            "expected_answer": item["expected_answer"], "trap": item.get("trap_note", ""),
            "source_passages": "\n\n".join(sources), "flags": "; ".join(item["flags"]),
            "decision": "", "edited_question": "", "comment": ""})
        judged_by_design = item["kind"] == "unanswerable" and item["qtype"] != "absent_detail"   # gold is empty
        if item["item_id"] in sample and not judged_by_design:
            for passage_id in blind_pairs(item, config.HAND_CHECK_PAIRS_PER_ITEM, set(item["sources"])):
                pair_rows.append({"item_id": item["item_id"], "question": item["question"], "passage_id": passage_id,
                                  "document": by_id.at[passage_id, "title"], "passage": by_id.at[passage_id, "text"],
                                  "relevant": "", "comment": ""})
    random.Random(config.SEED).shuffle(pair_rows)   # the judge's choice order must not show
    pair_rows = [{"pair_id": f"pair-{i:03d}", **row} for i, row in enumerate(pair_rows, 1)]
    config.DEV_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(question_rows).to_csv(config.DEV_DIR / "hand_check_questions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(pair_rows).to_csv(config.DEV_DIR / "hand_check_relevance.csv", index=False, encoding="utf-8-sig")
    words = sum(len(f"{r['question']} {r['source_passages']}".split()) for r in question_rows)
    words += sum(len(f"{r['question']} {r['passage']}".split()) for r in pair_rows)
    return {"questions": len(question_rows),
            "flagged_outside_sample": sum(r["why"] == "flagged" for r in question_rows),
            "relevance_pairs": len(pair_rows), "words_to_read": words,
            "minutes_estimate": round(words / WORDS_PER_MINUTE + 0.25 * (len(question_rows) + len(pair_rows)))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, help="only every k-th spec, about this many (smoke run)")
    args = parser.parse_args()
    started, clock = datetime.now(timezone.utc).replace(microsecond=0), time.perf_counter()

    index = load_index()
    passages = index.passages
    paragraphs = {(doc.doc_id, n): text for doc in corpus.load_documents() for n, text in doc.paragraphs}
    specs = all_specs(passages, index.vectors)
    if args.limit:
        specs = specs[::max(1, len(specs) // args.limit)][:args.limit]
    cache = LLMCache(config.LLM_CACHE_FILE, config.OFFLINE_LLM_ROLE)
    outputs = cache.complete_many([generation_request(s, passages) for s in specs], config.LLM_WORKERS)

    items, kept_specs, failed = [], [], []
    for spec, output in zip(specs, outputs):
        parsed = parse_question(output)
        if parsed is None:
            failed.append(spec.item_id)
            continue
        meetings = sorted({passages.at[r, "meeting_date"] for r in spec.rows})
        items.append({"item_id": spec.item_id, "kind": spec.kind, "qtype": spec.qtype, "bank": spec.bank,
                      "question": parsed["question"], "expected_answer": parsed["answer"], "meetings": meetings,
                      "sources": [passages.at[r, "passage_id"] for r in spec.rows],
                      "params": {k: v for k, v in spec.params.items() if k != "bank_name"},
                      "trap_note": TRAP_NOTES[spec.qtype].format(**spec.params) if spec.kind == "unanswerable" else "",
                      "prompt_versions": {"dev": prompts.DEV_PROMPT_VERSION, "judge": prompts.JUDGE_PROMPT_VERSION}})
        kept_specs.append(spec)
    generation_s = time.perf_counter() - clock

    pools = [build_pool(index, item["question"], spec.bank, item["meetings"], spec.rows)
             for item, spec in zip(items, kept_specs)]
    pairs = [(item["question"], row) for item, pool in zip(items, pools) for row, _ in pool]
    grades = iter(judge_pairs(cache, index, pairs))
    for item, spec, pool in zip(items, kept_specs, pools):
        finish_item(item, spec, pool, [next(grades) for _ in pool], passages, paragraphs)

    sample = set(hand_check_sample(items, config.HAND_CHECK_SHARE))
    config.DEV_DIR.mkdir(parents=True, exist_ok=True)
    with (config.DEV_DIR / "items.jsonl").open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item | {"hand_check": item["item_id"] in sample}, ensure_ascii=False) + "\n")
    hand_check = write_hand_check(items, sample, passages)

    report_path = config.DEV_DIR / "generation_report.json"
    previous = json.loads(report_path.read_text()) if report_path.exists() else {}
    cost = logged_cost(started, config.OFFLINE_LLM_ROLE)
    report = {
        "generated_at": started.isoformat(), "seed": config.SEED, "model": cache.model,
        "prompt_versions": {"dev": prompts.DEV_PROMPT_VERSION, "judge": prompts.JUDGE_PROMPT_VERSION},
        "specs": len(specs), "items": len(items), "generation_failed": failed,
        "items_per_type": dict(Counter(f"{i['kind']}/{i['qtype']}" for i in items)),
        "judged_pairs": len(pairs), "grades": dict(Counter(str(p["grade"]) for i in items for p in i["pool"])),
        "mean_pool_size": round(len(pairs) / max(1, len(items)), 1),
        "mean_gold_paragraphs_answerable": round(sum(len(i["gold"]) for i in items if i["gold"])
                                                 / max(1, sum(bool(i["gold"]) for i in items)), 2),
        "flagged_items": sum(bool(i["flags"]) for i in items), "hand_check": hand_check,
        "questions_copying_5_words": sum(i["copies_source"] for i in items),
        "llm_cost_this_run": cost,
        "llm_cost_usd_cumulative": round(previous.get("llm_cost_usd_cumulative", 0) + cost["cost_usd"], 4),
        "timings_s": {"generation": round(generation_s, 1), "total": round(time.perf_counter() - clock, 1)},
        "config": {k: getattr(config, k) for k in ("POOL_K", "POOL_MEETING_K", "HAND_CHECK_SHARE", "DEV_MIN_WORDS",
                                                   "DEV_PAIR_SIMILARITY", "EMBED_MODEL", "EMBED_QUERY_PREFIX")},
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    shown = ("items", "generation_failed", "items_per_type", "judged_pairs", "grades", "flagged_items", "hand_check",
             "llm_cost_this_run", "timings_s")
    print(json.dumps({k: report[k] for k in shown}, indent=1))


if __name__ == "__main__":
    main()
