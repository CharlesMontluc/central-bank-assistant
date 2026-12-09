"""Step A decisions of each rule setting on the dev and tuning questions (never the test set). No model.

    python -m rag.audit_rules --provisional        # -> rag/results/step_a_rules.json

For the forecast rule (off / on): Step A refusals of answerable questions (false refusals, with their ids)
and of traps by type, on the dev and the tuning questions. For the next-meeting rule: the dev and tuning
questions whose date filter changes, with the meetings added.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

import pandas as pd

from rag import config
from rag.query import Calendar, understand


def audit(questions: list[dict], calendar: Calendar) -> dict:
    out = {}
    for forecast in (False, True):
        plans = {q["id"]: understand(q["question"], q["bank"], calendar, forecast=forecast) for q in questions}
        refused = [q for q in questions if plans[q["id"]].refusal]
        out[f"forecast_rule_{'on' if forecast else 'off'}"] = {
            s: {"answerable_refused": [q["id"] for q in refused if q["set"] == s and q["answerable"]],
                "traps_refused": f"{sum(q['set'] == s and not q['answerable'] for q in refused)}/"
                                 f"{sum(q['set'] == s and not q['answerable'] for q in questions)}",
                "traps_refused_by_type": dict(Counter(q["type"] for q in refused
                                                      if q["set"] == s and not q["answerable"])),
                "forecast_refusals": [q["id"] for q in refused
                                      if q["set"] == s and "forecast" in plans[q["id"]].notes]}
            for s in ("dev", "tuning")}
    changed = {}
    for q in questions:
        off = understand(q["question"], q["bank"], calendar, next_meeting=False)
        on = understand(q["question"], q["bank"], calendar, next_meeting=True)
        if off.groups != on.groups:
            changed[q["id"]] = {"set": q["set"], "answerable": q["answerable"],
                                "added": sorted({d for g in on.groups for d in g} - {d for g in off.groups for d in g})}
    out["next_meeting_rule_changes"] = changed
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--provisional", action="store_true", help="dev items before the hand check")
    args = parser.parse_args()
    from rag.eval_retrieval import load_dev

    tuning = [q | {"set": "tuning"} for q in json.loads(config.QUESTIONS_FILE.read_text(encoding="utf-8"))
              if q["set"] == "tuning"]
    dev = [{"id": i["item_id"], "set": "dev", "type": i["qtype"], "answerable": i["answerable"], "bank": "All",
            "question": i["question"]} for i in load_dev(args.provisional)]
    calendar = Calendar.from_passages(pd.read_parquet(config.INDEX_DIR / config.PASSAGES_FILE,
                                                      columns=["bank", "meeting_date", "is_meeting"]))
    result = audit(dev + tuning, calendar)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / "step_a_rules.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
