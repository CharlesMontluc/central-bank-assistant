"""Score every prediction file in classifier/predictions/ on the human test set.

For each system: accuracy and macro-F1 with 95% bootstrap intervals, overall, per bank (Fed / ECB)
and per period (before 2022 / 2022 onwards); confusion matrices; paired bootstrap tests of every
system against a reference (default: FOMC-RoBERTa off the shelf, the finance-specific baseline).
Fine-tuned runs with several seeds are also summarised as mean +/- standard deviation.

Outputs: classifier/results/results.md and results.csv.

Usage:
    python -m classifier.evaluate
    python -m classifier.evaluate --reference finetuned_human_seed42
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from classifier.baselines import PREDICTIONS
from classifier.data import load_test
from classifier.labels import LABELS
from classifier.metrics import bootstrap_ci, confusion, paired_bootstrap, scores

RESULTS = Path(__file__).resolve().parent / "results"


def slices(test: pd.DataFrame) -> dict[str, pd.Series]:
    return {"all": pd.Series(True, index=test.index),
            "fed": test["bank"] == "fed", "ecb": test["bank"] == "ecb",
            "before_2022": test["year"] < 2022, "2022_onwards": test["year"] >= 2022}


def load_predictions(test: pd.DataFrame, pred_dir: Path = PREDICTIONS) -> dict[str, pd.Series]:
    preds = {}
    for path in sorted(pred_dir.glob("*.csv")):
        df = pd.read_csv(path).set_index("id").reindex(test["id"])
        if df["pred"].isna().any():
            raise SystemExit(f"{path.name}: missing predictions for some test rows")
        preds[path.stem] = df["pred"].reset_index(drop=True)
    return preds


def evaluate(test: pd.DataFrame, preds: dict[str, pd.Series], reference: str | None) -> tuple[pd.DataFrame, list[str]]:
    rows, md = [], []
    for system, pred in preds.items():
        for name, mask in slices(test).items():
            f1, low, high = bootstrap_ci(test.loc[mask, "label"], pred[mask])
            acc = scores(test.loc[mask, "label"], pred[mask])["accuracy"]
            row = {"system": system, "slice": name, "n": int(mask.sum()), "accuracy": acc,
                   "macro_f1": f1, "macro_f1_low": low, "macro_f1_high": high}
            if reference in preds and system != reference:
                test_ = paired_bootstrap(test.loc[mask, "label"], pred[mask], preds[reference][mask])
                row.update({f"vs_ref_{k}": v for k, v in test_.items()})
            rows.append(row)
    table = pd.DataFrame(rows)

    md.append("# Tone classifier: results on the human test set\n")
    md.append(f"{len(test)} sentences ({(test.bank == 'fed').sum()} Fed, {(test.bank == 'ecb').sum()} ECB; "
              f"{(test.year >= 2022).sum()} from 2022 onwards). Macro-F1 with 95% bootstrap interval "
              f"(1,000 resamples); accuracy in brackets.\n")
    md.append("| system | all | Fed | ECB | before 2022 | 2022 onwards |")
    md.append("|---|---|---|---|---|---|")
    for system in preds:
        cells = []
        for name in slices(test):
            r = table[(table.system == system) & (table.slice == name)].iloc[0]
            cells.append(f"{r.macro_f1:.3f} [{r.macro_f1_low:.3f}, {r.macro_f1_high:.3f}] ({r.accuracy:.3f})")
        md.append(f"| {system} | " + " | ".join(cells) + " |")

    seeds = _seed_summary(table)
    if seeds:
        md += ["", "## Fine-tuned runs over seeds (macro-F1, mean +/- std)", "", *seeds]

    if reference in preds:
        md += ["", f"## Paired bootstrap against `{reference}` (macro-F1 difference, 95% interval, p-value)", "",
               "| system | all | Fed | ECB |", "|---|---|---|---|"]
        for system in preds:
            if system == reference:
                continue
            cells = []
            for name in ("all", "fed", "ecb"):
                r = table[(table.system == system) & (table.slice == name)].iloc[0]
                cells.append(f"{r.vs_ref_diff:+.3f} [{r.vs_ref_low:+.3f}, {r.vs_ref_high:+.3f}] p={r.vs_ref_p_value:.3f}")
            md.append(f"| {system} | " + " | ".join(cells) + " |")

    md += ["", "## Confusion matrices (rows: true label, columns: predicted; order " + ", ".join(LABELS) + ")", ""]
    for system, pred in preds.items():
        m = confusion(test["label"], pred)
        md.append(f"- **{system}**: " + " / ".join(" ".join(f"{v:4d}" for v in row) for row in m))
    return table, md


def _seed_summary(table: pd.DataFrame) -> list[str]:
    groups: dict[str, list[str]] = {}
    for system in table["system"].unique():
        match = re.match(r"(finetuned_.+)_seed\d+$", system)
        if match:
            groups.setdefault(match.group(1), []).append(system)
    lines = []
    for group, systems in sorted(groups.items()):
        if len(systems) < 2:
            continue
        cells = []
        for name in ("all", "fed", "ecb"):
            vals = table[(table.system.isin(systems)) & (table.slice == name)]["macro_f1"]
            cells.append(f"{name}: {vals.mean():.3f} +/- {vals.std(ddof=1):.3f}")
        lines.append(f"- **{group}** ({len(systems)} seeds): " + "; ".join(cells))
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", default="fomc_roberta")
    args = parser.parse_args()
    test = load_test()
    preds = load_predictions(test)
    if not preds:
        raise SystemExit(f"no prediction files in {PREDICTIONS}")
    table, md = evaluate(test, preds, args.reference)
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "results.csv", index=False)
    (RESULTS / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
