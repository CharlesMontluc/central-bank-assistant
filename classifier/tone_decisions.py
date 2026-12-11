"""Objective check on 2022-2026, where no human labels exist (handover, section 6.5).

For every Fed and ECB monetary policy statement in the corpus: classify its sentences, compute
document_tone = (n_hawkish - n_dovish) / n_sentences, and compare it with the decision taken at that
meeting (data/decisions.csv). Expected: higher tone at hikes, lower at cuts. Exceptions ("dovish
hike", "hawkish hold") are failure-analysis material.

Outputs in classifier/:
    tone_decisions.csv   bank, meeting_date, decision, change_bp, n_sentences, n_hawkish, n_dovish,
                         tone, tone_change (vs the previous meeting of the same bank)
    tone_decisions.md    mean tone by bank and decision, the largest exceptions
    tone_decisions.png   tone over time for each bank, points coloured by decision

Uses classifier.predict (CLASSIFIER_MODEL, else classifier/model/, else FOMC-RoBERTa): run it after
the retained model is chosen. GPU advised (about 2,000 sentences), CPU works.

Usage:
    python -m classifier.tone_decisions
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

from classifier.predict import classify, model_name, tone_score

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
COLOURS = {"hike": "#c0392b", "hold": "#7f8c8d", "cut": "#27ae60"}   # red hawkish, grey, green dovish


def compute(sentences: pd.DataFrame, decisions: pd.DataFrame, classify_fn=classify) -> pd.DataFrame:
    rows = []
    for d in decisions.itertuples():
        texts = sentences.loc[sentences["doc_id"] == d.doc_id, "text"].tolist()
        labels = [r["label"] for r in classify_fn(texts)]
        rows.append({"bank": d.bank, "meeting_date": d.meeting_date, "decision": d.decision,
                     "change_bp": d.change_bp, "doc_id": d.doc_id, "n_sentences": len(labels),
                     "n_hawkish": labels.count("hawkish"), "n_dovish": labels.count("dovish"),
                     "tone": tone_score(labels)})
    table = pd.DataFrame(rows).sort_values(["bank", "meeting_date"]).reset_index(drop=True)
    table["tone_change"] = table.groupby("bank")["tone"].diff()
    return table


def summarise(table: pd.DataFrame, model: str) -> list[str]:
    md = ["# Statement tone vs rate decisions, 2022-2026", "",
          f"Model: `{model}`. Tone = (hawkish - dovish) / sentences of each monetary policy statement.", "",
          "| bank | decision | meetings | mean tone | min | max |", "|---|---|---|---|---|---|"]
    for (bank, decision), g in table.groupby(["bank", "decision"]):
        md.append(f"| {bank} | {decision} | {len(g)} | {g.tone.mean():+.3f} | {g.tone.min():+.3f} | {g.tone.max():+.3f} |")
    md += ["", "Spearman rank correlation between statement tone and the rate change in bp, per bank:", "",
           "| bank | meetings | Spearman rho | p-value |", "|---|---|---|---|"]
    for bank, g in table.groupby("bank"):
        rho, p = spearmanr(g.tone, g.change_bp)
        md.append(f"| {bank} | {len(g)} | {rho:.3f} | {p:.2g} |")
    md += ["", "Largest exceptions (candidates for the failure analysis):", ""]
    hikes = table[table.decision == "hike"].nsmallest(3, "tone")
    cuts = table[table.decision == "cut"].nlargest(3, "tone")
    for label, rows in (("lowest-tone hikes (\"dovish hikes\")", hikes), ("highest-tone cuts", cuts)):
        md.append(f"- {label}: " + "; ".join(f"{r.bank} {r.meeting_date} ({r.tone:+.2f})" for r in rows.itertuples()))
    holds = table[table.decision == "hold"].nlargest(3, "tone")
    md.append("- most hawkish holds: " + "; ".join(f"{r.bank} {r.meeting_date} ({r.tone:+.2f})" for r in holds.itertuples()))
    return md


def plot(table: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, sharey=True)
    for ax, bank in zip(axes, ("fed", "ecb")):
        g = table[table.bank == bank].assign(date=lambda t: pd.to_datetime(t.meeting_date))
        ax.plot(g.date, g.tone, color="#bbbbbb", linewidth=1, zorder=1)
        for decision, colour in COLOURS.items():
            s = g[g.decision == decision]
            ax.scatter(s.date, s.tone, color=colour, label=decision, s=28, zorder=2)
        ax.axhline(0, color="#999999", linewidth=0.6)
        ax.set_title({"fed": "Federal Reserve", "ecb": "European Central Bank"}[bank], fontsize=10, loc="left")
        ax.set_ylabel("statement tone")
    axes[0].legend(frameon=False, ncol=3, fontsize=9)
    fig.suptitle("Statement tone (hawkish - dovish share) and the rate decision at each meeting", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    sentences = pd.read_csv(DATA / "sentences.csv")
    decisions = pd.read_csv(DATA / "decisions.csv")
    model = model_name()
    print(f"classifying {len(decisions)} statements with {model}")
    table = compute(sentences, decisions)
    table.to_csv(HERE / "tone_decisions.csv", index=False)
    md = summarise(table, model)
    (HERE / "tone_decisions.md").write_text("\n".join(md) + "\n")
    plot(table, HERE / "tone_decisions.png")
    print("\n".join(md))
    print(f"-> {HERE / 'tone_decisions.png'}")


if __name__ == "__main__":
    main()
