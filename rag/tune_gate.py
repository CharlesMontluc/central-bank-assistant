"""Tune the confidence gate on the 10 tuning questions (passation 5.4.1), with the dev set as a check.

    python -m rag.tune_gate --provisional        # -> rag/results/gate.json, rag/results/gate_scores.png

For every tuning question and dev item, answer_debug(..., use_llm=False) with the gate off gives Step A's
decision and the best reranker score. Among the tuning questions that reach the gate, the threshold
maximises correct refusals minus false refusals; on a tie the lowest wins, because a false refusal costs more
than a missed trap (the LLM can still answer NOT_IN_DOCUMENTS). If no threshold separates them, the gate
keeps a safety floor at half the lowest score of an answerable question (tuning and dev), which still stops
off-topic questions. The chosen value is written to gate.json; copy it into config.GATE_THRESHOLD.

--with-llm also asks the LLM for every question that reaches the gate, so the end-to-end outcome of any
threshold is known: a question is refused by Step A, by the gate (score below it), or by the LLM
(NOT_IN_DOCUMENTS). The threshold is then chosen on that end-to-end outcome of the tuning questions (same
rule: correct minus false refusals, lowest on ties, safety floor when the lowest is 0), which is what the
user sees; gate.json lists the outcome of every candidate on the tuning and dev sets. --rechoose recomputes
the choice from the rows already in gate.json, without calling any model.
"""
from __future__ import annotations

import argparse
import json

from rag import config


def candidates(scores: list[float]) -> list[float]:
    values = sorted(set(scores))
    return [0.0] + [round((a + b) / 2, 4) for a, b in zip(values, values[1:])]


def choose_threshold(answerable: list[float], unanswerable: list[float], floor_from: list[float]) -> dict:
    """answerable / unanswerable: best scores of the tuning questions that reach the gate."""
    def gain(t: float) -> int:
        return sum(s < t for s in unanswerable) - sum(s < t for s in answerable)

    best = max(candidates(answerable + unanswerable), key=lambda t: (gain(t), -t))
    if gain(best) > 0:
        return {"threshold": best, "rule": "best separation on the tuning questions", "gain": gain(best)}
    floor = round(min(floor_from) / 2, 4) if floor_from else 0.0
    return {"threshold": floor, "rule": "no separation on the tuning questions: safety floor at half the lowest "
                                        "answerable score (tuning + dev)", "gain": 0}


def score(items: list[dict], with_llm: bool = False) -> list[dict]:
    from rag import rag

    config.GATE_THRESHOLD = 0.0          # gate off: we want every score
    rows = []
    for item in items:
        trace = rag.answer_debug(item["question"], item.get("bank_filter", "All"), use_llm=with_llm)
        reached_llm = with_llm and trace.get("gate") is not None and not trace["result"]["error"]
        rows.append({"id": item["id"], "set": item["set"], "type": item["type"], "answerable": item["answerable"],
                     "step_a_refusal": bool(trace.get("plan", {}).get("refusal")),
                     "best": trace.get("gate", {}).get("best_score"),
                     "llm_refused": trace["result"]["refused"] if reached_llm else None,
                     "llm_error": trace["result"]["error"] if with_llm else None})
    return rows


def end_to_end(rows: list[dict], threshold: float) -> dict:
    """Refusals at a threshold when every question reaching the gate was also answered by the LLM."""
    out = {}
    for s in ("tuning", "dev"):
        def refused(r: dict) -> bool:
            return r["step_a_refusal"] or r["best"] < threshold or bool(r["llm_refused"])

        part = [r for r in rows if r["set"] == s]
        out[s] = {"traps_refused": f"{sum(refused(r) for r in part if not r['answerable'])}/"
                                   f"{sum(not r['answerable'] for r in part)}",
                  "answerable_refused": f"{sum(refused(r) for r in part if r['answerable'])}/"
                                        f"{sum(r['answerable'] for r in part)}"}
    return out


def choose_end_to_end(rows: list[dict]) -> dict:
    """Threshold maximising correct minus false end-to-end refusals on the tuning questions."""
    tuning = [r for r in rows if r["set"] == "tuning"]

    def gain(t: float) -> int:
        refused = [r for r in tuning if r["step_a_refusal"] or r["best"] < t or r["llm_refused"]]
        return sum(not r["answerable"] for r in refused) - sum(r["answerable"] for r in refused)

    gated = [r for r in rows if not r["step_a_refusal"]]
    best = max(candidates([r["best"] for r in gated if r["set"] == "tuning"]), key=lambda t: (gain(t), -t))
    if best > 0:
        return {"threshold": best, "rule": "end-to-end, best on the tuning questions", "gain": gain(best)}
    floor = round(min(r["best"] for r in gated if r["answerable"]) / 2, 4)
    return {"threshold": floor, "rule": "end-to-end on the tuning questions: every threshold up to the lowest "
                                        "answerable score ties, so the safety floor (half the lowest answerable "
                                        "score, tuning + dev) is kept for off-topic questions", "gain": gain(floor)}


def check_counts(rows: list[dict], t: float) -> dict:
    """Per set: refusals by Step A and by the gate at threshold t, and traps left to the LLM."""
    out = {}
    for s in ("tuning", "dev"):
        part = [r for r in rows if r["set"] == s]
        gated = [r for r in part if not r["step_a_refusal"]]
        out[s] = {"step_a_refusals_answerable": sum(r["step_a_refusal"] for r in part if r["answerable"]),
                  "step_a_refusals_traps": sum(r["step_a_refusal"] for r in part if not r["answerable"]),
                  "gate_refusals_answerable": sum(r["best"] < t for r in gated if r["answerable"]),
                  "gate_refusals_traps": sum(r["best"] < t for r in gated if not r["answerable"]),
                  "traps_left_to_the_llm": sum(r["best"] >= t for r in gated if not r["answerable"]),
                  "n": len(part)}
    return out


def plot(rows: list[dict], threshold: float, path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 2.8))
    for i, (label, keep) in enumerate([("answerable", True), ("unanswerable (reaching the gate)", False)]):
        for s, marker in (("dev", "o"), ("tuning", "D")):
            xs = [r["best"] for r in rows if r["answerable"] is keep and r["set"] == s and not r["step_a_refusal"]]
            ax.scatter(xs, [i + (0.12 if s == "tuning" else -0.12)] * len(xs), marker=marker, alpha=0.6,
                       label=f"{label}, {s}")
    ax.axvline(threshold, color="black", linestyle="--", linewidth=1)
    ax.set_xscale("log")
    ax.set_yticks([0, 1], ["answerable", "unanswerable"])
    ax.set_xlabel("best reranker score (log scale); dashed line = gate")
    ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--provisional", action="store_true", help="dev items before the hand check")
    parser.add_argument("--with-llm", action="store_true", help="also ask the LLM (end-to-end refusals)")
    parser.add_argument("--rechoose", action="store_true", help="recompute the choice from gate.json's rows")
    args = parser.parse_args()
    if args.rechoose:
        report = json.loads((config.RESULTS_DIR / "gate.json").read_text(encoding="utf-8"))
        report["choice_gate_only"] = report.get("choice_gate_only", report["choice"])
        report["choice"] = choose_end_to_end(report["rows"])
        report["end_to_end"][str(report["choice"]["threshold"])] = end_to_end(report["rows"],
                                                                           report["choice"]["threshold"])
        report["check"] = check_counts(report["rows"], report["choice"]["threshold"])
        (config.RESULTS_DIR / "gate.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
        plot(report["rows"], report["choice"]["threshold"], config.RESULTS_DIR / "gate_scores.png")
        print(json.dumps({"choice": report["choice"], "gate_only_choice": report["choice_gate_only"],
                          "end_to_end": report["end_to_end"][str(report["choice"]["threshold"])]}, indent=1))
        return

    import torch

    from rag.eval_retrieval import load_dev

    torch.set_num_threads(config.EVAL_THREADS)
    tuning = [q | {"bank_filter": q["bank"]} for q in json.loads(config.QUESTIONS_FILE.read_text(encoding="utf-8"))
              if q["set"] == "tuning"]
    dev = [{"id": i["item_id"], "set": "dev", "type": i["qtype"], "answerable": i["answerable"],
            "question": i["question"]} for i in load_dev(args.provisional)]
    rows = score(tuning, args.with_llm) + score(dev, args.with_llm)
    gated = [r for r in rows if not r["step_a_refusal"]]
    tune = [r for r in gated if r["set"] == "tuning"]
    choice = choose_threshold([r["best"] for r in tune if r["answerable"]],
                              [r["best"] for r in tune if not r["answerable"]],
                              [r["best"] for r in gated if r["answerable"]])
    t = choice["threshold"]
    report = {"choice": choice, "rows": rows}
    if args.with_llm:
        report["choice_gate_only"], report["choice"] = choice, choose_end_to_end(rows)
        thresholds = sorted({0.0, t, report["choice"]["threshold"], *candidates([r["best"] for r in gated])})
        report["end_to_end"] = {str(x): end_to_end(rows, x) for x in thresholds}
        t = report["choice"]["threshold"]
    report["check"] = check_counts(rows, t)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / "gate.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    plot(rows, t, config.RESULTS_DIR / "gate_scores.png")
    print(json.dumps({k: report[k] for k in ("choice", "check")}, indent=1))


if __name__ == "__main__":
    main()
