"""Apply the hand check to the generated dev items, and measure the LLM judge against the human.

    python -m rag.dev_merge          # after rag/dev/hand_check_*.csv are filled (rag/dev/HAND_CHECK.md)

- Questions: drop -> removed; edit -> question replaced, gold kept (the edit keeps the same source);
  keep or edit -> origin "hand_verified"; items not reviewed stay "generated". Every reviewed row needs a
  decision.
- Relevance: the human grade vs the judge's grade on the same pair -> rag/dev/judge_agreement.json (on the
  filled rows; skipped, and said so, while the file is empty).
- Test set: if rag/questions.json exists, dev items sharing a gold paragraph with a test question or nearly
  repeating one are removed; only their number is printed (the test set stays unread). Tuning questions
  are not used: overlap with them does not leak the test set.
Writes rag/dev_questions.jsonl, the dev set every evaluation runs on.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from rag import config, metrics
from rag.retrieve import tokenize

DECISIONS = ("keep", "edit", "drop")
# Dev items removed after the end-to-end failure analysis (report section 3a): generated as traps, but the
# documents answer them, so refusing them would be wrong.
REVIEW_DROPS = {
    "dev-098": "gold label wrong, answer is in the documents: generated as a forecast trap, but its second half "
               "(will inflation reach 2% by 2027?) is answered by the staff projections in the minutes",
    "dev-115": "gold label wrong, answer is in the documents: generated as an absent-detail trap, but the 2027 "
               "revision it asks for is in the June 2026 account (ecb_account_20260709, paragraph 20)",
}
NEAR_DUPLICATE_JACCARD = 0.6
PASSAGE_ID_RE = re.compile(r"^(?P<doc_id>.+)_p(?P<paragraph>\d+)(?:_c\d+)?$")


def read_decisions(path: Path) -> dict[str, tuple[str, str]]:
    rows = pd.read_csv(path, encoding="utf-8-sig", dtype=str).fillna("")
    out, errors = {}, []
    for row in rows.itertuples():
        decision = row.decision.strip().lower()
        if decision not in DECISIONS:
            errors.append(f"{row.item_id}: decision {row.decision!r} is not keep / edit / drop")
        elif decision == "edit" and not row.edited_question.strip():
            errors.append(f"{row.item_id}: edit without an edited_question")
        out[row.item_id] = (decision, row.edited_question.strip())
    if errors:
        raise ValueError("hand_check_questions.csv:\n" + "\n".join(errors))
    return out


def dev_record(item: dict, decision: tuple[str, str] | None) -> dict:
    """The fields evaluations need. grades: every judged paragraph (best grade over its chunks, 0 included,
    so an evaluation can tell "judged not relevant" from "never judged")."""
    grades: dict[tuple[str, int], int] = {}
    for p in item["pool"]:
        if p["grade"] is not None:
            match = PASSAGE_ID_RE.match(p["passage_id"])
            key = (match["doc_id"], int(match["paragraph"]))
            grades[key] = max(grades.get(key, 0), p["grade"])
    return {
        "item_id": item["item_id"], "kind": item["kind"], "qtype": item["qtype"], "bank": item["bank"],
        "question": decision[1] if decision and decision[0] == "edit" else item["question"],
        "answerable": item["kind"] != "unanswerable", "gold": item["gold"], "meetings": item["meetings"],
        "grades": [{"doc_id": d, "paragraph": n, "grade": g} for (d, n), g in sorted(grades.items())],
        "origin": "hand_verified" if decision else "generated", "edited": bool(decision and decision[0] == "edit"),
        "copies_source": item["copies_source"], "trap": item.get("trap_note", ""),
    }


def judge_agreement(items: list[dict], relevance: pd.DataFrame) -> dict:
    """Human grade vs judge grade on the same pairs. Binary = relevant (grade >= 1) or not. When the human gives
    no 2 the scale is effectively binary: the judge's 2 vs 1 split (recall@10 counts only 2) is not checked."""
    judge = {(i["item_id"], p["passage_id"]): p["grade"] for i in items for p in i["pool"]}
    pairs = []
    for row in relevance.itertuples():
        human = str(row.relevant).strip().split(".")[0]
        if human not in ("0", "1", "2"):
            raise ValueError(f"hand_check_relevance.csv {row.pair_id}: relevant must be 0, 1 or 2")
        pairs.append((int(human), judge[(row.item_id, row.passage_id)]))
    human, model = [h for h, _ in pairs], [m for _, m in pairs]
    relevant_h, relevant_m = [h >= 1 for h in human], [m >= 1 for m in model]
    counts = Counter(pairs)
    used = sorted(set(human))
    out = {
        "pairs": len(pairs),
        "human_grades_used": used,
        "scale": "3 grades" if 2 in used else ("effectively binary: the human gave no 2, so only relevant (>= 1) "
                                               "vs not is checked, not the judge's 2 vs 1 split"),
        "binary_agreement": round(sum(h == m for h, m in zip(relevant_h, relevant_m)) / len(pairs), 3),
        "kappa_binary": round(metrics.cohen_kappa(relevant_h, relevant_m), 3),
        "exact_agreement": round(sum(h == m for h, m in pairs) / len(pairs), 3),
        "kappa_3_grades": round(metrics.cohen_kappa(human, model), 3),
        "judge_2_rated_relevant_by_human": f"{sum(h >= 1 for h, m in pairs if m == 2)}/{model.count(2)}",
        "confusion_human_by_judge": {f"human {h}": {f"judge {m}": counts[(h, m)] for m in (0, 1, 2)}
                                     for h in (0, 1, 2)},
    }
    if 2 in used:
        said_two = [h for h, m in pairs if m == 2]
        out |= {"judge_2_confirmed_by_human": f"{said_two.count(2)}/{len(said_two)}",
                "human_2_missed_by_judge": f"{sum(m != 2 for h, m in pairs if h == 2)}/{human.count(2)}"}
    return out


def overlap_with_questions(records: list[dict], questions: list[dict]) -> set[str]:
    """Dev items sharing a gold paragraph with a test/tuning question, or with word-set Jaccard >= 0.6."""
    gold = {(g["doc_id"], g["paragraph"]) for q in questions for g in q.get("gold_paragraphs", [])}
    words = [set(tokenize(q.get("question", ""))) for q in questions]
    out = set()
    for r in records:
        mine = set(tokenize(r["question"]))
        jaccard = max((len(mine & w) / len(mine | w) for w in words if mine | w), default=0.0)
        if jaccard >= NEAR_DUPLICATE_JACCARD or any((g["doc_id"], g["paragraph"]) in gold for g in r["gold"]):
            out.add(r["item_id"])
    return out


def load_test_questions() -> list[dict] | None:
    """The set == "test" entries of rag/questions.json, for the blind overlap check only; None if absent."""
    path = config.INDEX_DIR / "questions.json"
    if not path.exists():
        return None
    return [q for q in json.loads(path.read_text(encoding="utf-8")) if q.get("set") == "test"]


def merge(items: list[dict], decisions: dict[str, tuple[str, str]], questions: list[dict] | None = None,
          drops: dict[str, str] = REVIEW_DROPS) -> dict:
    """drops: items removed after review, with the reason (REVIEW_DROPS; pass {} to keep them)."""
    records = [dev_record(i, decisions.get(i["item_id"])) for i in items
               if decisions.get(i["item_id"], ("",))[0] != "drop" and i["item_id"] not in drops]
    overlap = overlap_with_questions(records, questions) if questions else set()
    records = [r for r in records if r["item_id"] not in overlap]
    summary = {"generated_items": len(items), "dropped_by_hand": sum(d == "drop" for d, _ in decisions.values()),
               "edited": sum(d == "edit" for d, _ in decisions.values()), "removed_test_overlap": len(overlap),
               "dropped_after_review": {i["item_id"]: drops[i["item_id"]] for i in items if i["item_id"] in drops},
               "dev_items": len(records), "origin": dict(Counter(r["origin"] for r in records)),
               "kinds": dict(Counter(r["kind"] for r in records))}
    return {"records": records, "summary": summary}


def main() -> None:
    with (config.DEV_DIR / "items.jsonl").open(encoding="utf-8") as f:
        items = [json.loads(line) for line in f]
    decisions = read_decisions(config.DEV_DIR / "hand_check_questions.csv")
    result = merge(items, decisions, load_test_questions())
    relevance = pd.read_csv(config.DEV_DIR / "hand_check_relevance.csv", encoding="utf-8-sig", dtype=str).fillna("")
    filled = relevance[relevance["relevant"].str.strip() != ""]
    agreement = ({"status": "not computed: hand_check_relevance.csv is not filled yet", "pairs": 0} if filled.empty
                 else judge_agreement(items, filled) | {"filled_pairs": f"{len(filled)}/{len(relevance)}"})
    with config.DEV_QUESTIONS_FILE.open("w", encoding="utf-8") as f:
        for record in result["records"]:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    (config.DEV_DIR / "judge_agreement.json").write_text(json.dumps(agreement, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"merge": result["summary"], "judge": agreement}, indent=1))


if __name__ == "__main__":
    main()
