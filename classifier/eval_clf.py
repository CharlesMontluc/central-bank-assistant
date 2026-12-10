"""Score every model on the human test set, in one pass (handover, section 6.5).

Reads classifier/predictions_test.csv (one column per model) and writes classifier/results_test.md
and results_test.csv:
- accuracy and macro-F1 per model, overall, for the Fed, the ECB and the ECB from 2022 (125
  sentences), with 95 % bootstrap intervals (1,000 resamples, seed 42); the Fed from 2022 (42
  sentences) is given for information only;
- paired bootstrap tests of every model against the retained model (macro-F1 difference);
- the confusion matrix of the retained model (default: finetuned_human, variant (b), retained because it
  is clearly better than (a) on the test set, as the handover allows).

Run it once, at the end, when every column is filled:
    python -m classifier.eval_clf
    python -m classifier.eval_clf --retained finetuned_llm
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from classifier.baselines import PREDICTIONS
from classifier.data import load_test
from classifier.labels import LABELS
from classifier.metrics import bootstrap_ci, confusion, paired_bootstrap, scores

HERE = Path(__file__).resolve().parent
ORDER = ["finetuned_llm", "finetuned_human", "finetuned_both", "base_probe", "zero_shot", "fomc_roberta", "llm_labeller"]
NAMES = {"finetuned_llm": "(a) roberta-base, LLM labels", "finetuned_human": "(b) roberta-base, human labels",
         "finetuned_both": "(c) roberta-base, LLM + human", "base_probe": "base model (frozen) + log. reg.",
         "zero_shot": "zero-shot prompt", "fomc_roberta": "FOMC-RoBERTa (off the shelf)",
         "llm_labeller": "LLM labeller"}


def slices(test: pd.DataFrame) -> dict[str, pd.Series]:
    return {"all": test["bank"].notna(), "fed": test["bank"] == "fed", "ecb": test["bank"] == "ecb",
            "ecb_2022+": (test["bank"] == "ecb") & (test["year"] >= 2022),
            "fed_2022+ (indicative)": (test["bank"] == "fed") & (test["year"] >= 2022)}


def evaluate(test: pd.DataFrame, preds: pd.DataFrame, retained: str) -> tuple[pd.DataFrame, list[str]]:
    models = [m for m in ORDER if m in preds] + [m for m in preds if m not in ORDER and m != "id"]
    rows = []
    for model in models:
        for name, mask in slices(test).items():
            y, p = test.loc[mask, "label"].to_numpy(), preds.loc[mask, model].to_numpy()
            f1, low, high = bootstrap_ci(y, p)
            row = {"model": model, "slice": name, "n": int(mask.sum()), "accuracy": scores(y, p)["accuracy"],
                   "macro_f1": f1, "macro_f1_low": low, "macro_f1_high": high}
            if retained in preds and model != retained:
                row.update({f"vs_retained_{k}": v for k, v in
                            paired_bootstrap(y, p, preds.loc[mask, retained].to_numpy()).items()})
            rows.append(row)
    table = pd.DataFrame(rows)

    sl = list(slices(test))
    n = {name: int(mask.sum()) for name, mask in slices(test).items()}
    md = ["# Tone classifier: results on the human test set", "",
          f"One pass on data/human_test.csv ({n['all']} sentences: {n['fed']} Fed, {n['ecb']} ECB). "
          "Macro-F1 with 95 % bootstrap interval (1,000 resamples, seed 42), accuracy in brackets.", "",
          "| model | " + " | ".join(f"{s} (n={n[s]})" for s in sl) + " |",
          "|---|" + "---|" * len(sl)]
    for model in models:
        cells = []
        for s in sl:
            r = table[(table.model == model) & (table.slice == s)].iloc[0]
            cells.append(f"{r.macro_f1:.3f} [{r.macro_f1_low:.3f}, {r.macro_f1_high:.3f}] ({r.accuracy:.3f})")
        md.append(f"| {NAMES.get(model, model)} | " + " | ".join(cells) + " |")

    if retained in preds:
        md += ["", f"## Paired bootstrap against the retained model, {NAMES.get(retained, retained)}", "",
               "Macro-F1 difference (model minus retained), 95 % interval, two-sided p-value.", "",
               "| model | all | fed | ecb | ecb_2022+ |", "|---|---|---|---|---|"]
        for model in models:
            if model == retained:
                continue
            cells = []
            for s in ("all", "fed", "ecb", "ecb_2022+"):
                r = table[(table.model == model) & (table.slice == s)].iloc[0]
                cells.append(f"{r.vs_retained_diff:+.3f} [{r.vs_retained_low:+.3f}, {r.vs_retained_high:+.3f}] "
                             f"p={r.vs_retained_p_value:.3f}")
            md.append(f"| {NAMES.get(model, model)} | " + " | ".join(cells) + " |")
        m = confusion(test["label"], preds[retained])
        md += ["", f"## Confusion matrix of the retained model ({NAMES.get(retained, retained)})", "",
               "| true \\ predicted | " + " | ".join(LABELS) + " |", "|---|" + "---|" * len(LABELS)]
        md += [f"| {label} | " + " | ".join(str(v) for v in row) + " |" for label, row in zip(LABELS, m)]
    return table, md


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--retained", default="finetuned_human")
    parser.add_argument("--predictions", type=Path, default=PREDICTIONS)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    test = load_test()
    preds = pd.read_csv(args.predictions).set_index("id").reindex(test["id"]).reset_index()
    missing = [c for c in preds if c != "id" and preds[c].isna().any()]
    if missing:
        raise SystemExit(f"incomplete predictions for: {missing}")
    table, md = evaluate(test, preds, args.retained)
    table.to_csv(args.out / "results_test.csv", index=False)
    (args.out / "results_test.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
