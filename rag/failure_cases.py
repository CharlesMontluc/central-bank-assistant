"""Re-run the dev failures of the end-to-end gate analysis with the final pipeline, for the failure analysis.

    python -m rag.failure_cases --provisional        # -> rag/results/failure_cases.json

Cases come from rag/results/gate.json at its chosen threshold: traps nobody refused (Step A, gate, LLM) and
answerable questions that were refused. Each is answered again by answer_debug() after warm_up(): question,
expected answer, Step A plan, gate score, the 5 passages, the answer. Claude has no temperature setting, so
the outcome of that earlier run is kept next to the new one: when they differ, the case is unstable.
"""
from __future__ import annotations

import argparse
import json

from rag import config


def select_cases(rows: list[dict], threshold: float) -> dict[str, list[str]]:
    """Dev ids of traps not refused and of answerable questions refused, end to end at the threshold."""
    def refused(r: dict) -> bool:
        return r["step_a_refusal"] or r["best"] < threshold or bool(r["llm_refused"])

    dev = [r for r in rows if r["set"] == "dev"]
    return {"traps_not_refused": [r["id"] for r in dev if not r["answerable"] and not refused(r)],
            "false_refusals": [r["id"] for r in dev if r["answerable"] and refused(r)]}


def describe(item: dict, trace: dict, earlier: dict, gold_meetings: dict[str, str]) -> dict:
    result = trace["result"]
    return {"item_id": item["item_id"], "type": item["qtype"], "question": item["question"],
            "expected": item["expected_answer"] or "(trap: should be refused)",
            "gold": [f"{g['doc_id']} para {g['paragraph']} ({gold_meetings.get(g['doc_id'], '?')})"
                     for g in item["gold"]],
            "step_a": trace.get("plan", {}).get("notes"), "gate": trace.get("gate"),
            "passages": trace.get("retrieved", [])[:5], "answer": result["answer"], "refused": result["refused"],
            "error": result["error"],
            "earlier_run": {"best": earlier.get("best"), "llm_refused": earlier.get("llm_refused")}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--provisional", action="store_true", help="the gate analysis ran on the provisional dev")
    args = parser.parse_args()
    gate = json.loads((config.RESULTS_DIR / "gate.json").read_text(encoding="utf-8"))
    cases = select_cases(gate["rows"], gate["choice"]["threshold"])
    with (config.DEV_DIR / "items.jsonl").open(encoding="utf-8") as f:
        items = {i["item_id"]: i for i in map(json.loads, f)}
    rows = {r["id"]: r for r in gate["rows"]}

    import torch

    from rag import rag

    torch.set_num_threads(config.EVAL_THREADS)
    print(json.dumps(rag.warm_up()))
    index, _ = rag._pipeline()
    meetings = dict(zip(index.passages["doc_id"], index.passages["meeting_date"]))
    out = {"threshold": gate["choice"]["threshold"], "provisional": args.provisional}
    for kind, ids in cases.items():
        out[kind] = [describe(items[i], rag.answer_debug(items[i]["question"], "All"), rows[i], meetings)
                     for i in ids]
    (config.RESULTS_DIR / "failure_cases.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n",
                                                         encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
