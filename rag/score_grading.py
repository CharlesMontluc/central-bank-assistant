"""Score the human grading of the RAG test answers (rag/grading/rubric.md, section 4) -> Table 2 of part B.

    python -m rag.score_grading                     # rag/grading/grading_sheet.csv -> rag/results/grading.{json,md}
    python -m rag.score_grading --sheet other.csv   # another sheet (e.g. a synthetic one)

Reads only the grade columns and the flags the test run wrote (id, answerable, system, refused, error); never
the questions or the answers. Prints aggregate numbers only.

Grades used for the results: final_accuracy / final_citations_ok when the sheet has these columns (the grades
after the two graders discussed); otherwise the grader 1 and grader 2 grades, which must then agree on every
row. Agreement between the graders is always measured on their grades before discussion.

Accuracy (correct / partial / wrong) is required on every row. On an unanswerable question, "correct" means a
correct refusal and "wrong" an answer that makes up the missing content (rubric, section 3).
citations_ok (yes / no) is required on every RAG row that was answered (refused = False); on the other rows it
may be empty or "n/a".
Two labels the graders used are read as their rubric equivalents: "correct_refusal" = "correct" (allowed on
unanswerable questions only) and "-" = no citations to grade.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from rag import config, metrics

ACCURACY = ("correct", "partial", "wrong")
CITATIONS = ("yes", "no")
NOT_APPLICABLE = ("", "n/a", "na")
ACCURACY_ALIASES = {"correct_refusal": "correct"}
CITATIONS_ALIASES = {"-": ""}
SYSTEMS = ("rag", "no_rag")
RESULTS_JSON = config.RESULTS_DIR / "grading.json"
RESULTS_MD = config.RESULTS_DIR / "grading.md"


class GradingError(ValueError):
    """The sheet is incomplete or inconsistent: nothing is scored."""


def _flag(value) -> bool:
    return str(value).strip().lower() in ("true", "1", "yes")


def _clean(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip().str.lower()


def load_sheet(path: Path) -> pd.DataFrame:
    """The sheet with normalised grades; raises GradingError if a required grade is missing or invalid."""
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    needed = ["id", "answerable", "system", "refused", "error", "grader1_accuracy", "grader1_citations_ok",
              "grader2_accuracy", "grader2_citations_ok"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise GradingError(f"the sheet has no column {', '.join(missing)}")
    out = pd.DataFrame({"id": df["id"].str.strip(), "system": _clean(df["system"]),
                        "answerable": df["answerable"].map(_flag), "refused": df["refused"].map(_flag),
                        "error": df["error"].fillna("").astype(str).str.strip() != ""})
    unknown = sorted(set(out["system"]) - set(SYSTEMS))
    if unknown:
        raise GradingError(f"unknown system {unknown}: expected {list(SYSTEMS)}")
    out["needs_citations"] = (out["system"] == "rag") & ~out["refused"]
    for who in ("grader1", "grader2", "final"):
        if who == "final" and "final_accuracy" not in df.columns and "final_citations_ok" not in df.columns:
            continue
        acc = _clean(df.get(f"{who}_accuracy", pd.Series("", index=df.index)))
        misplaced = (acc == "correct_refusal") & out["answerable"]
        if misplaced.any():
            raise GradingError(f"{who}_accuracy is correct_refusal on {misplaced.sum()} answerable row(s)")
        out[f"{who}_accuracy"] = acc.replace(ACCURACY_ALIASES)
        cit = _clean(df.get(f"{who}_citations_ok", pd.Series("", index=df.index)))
        out[f"{who}_citations_ok"] = cit.replace(CITATIONS_ALIASES)
    _check(out)
    return out


def _check(df: pd.DataFrame) -> None:
    problems = []
    graders = [w for w in ("grader1", "grader2", "final") if f"{w}_accuracy" in df.columns]
    for who in graders:
        acc, cit = df[f"{who}_accuracy"], df[f"{who}_citations_ok"]
        if (acc == "").any():
            problems.append(f"{who}_accuracy is empty on {(acc == '').sum()} row(s)")
        bad = ~acc.isin(("", *ACCURACY))
        if bad.any():
            problems.append(f"{who}_accuracy has {bad.sum()} value(s) other than {'/'.join(ACCURACY)}")
        empty = df["needs_citations"] & (cit == "")
        if empty.any():
            problems.append(f"{who}_citations_ok is empty on {empty.sum()} answered RAG row(s)")
        bad = ~cit.isin((*CITATIONS, *NOT_APPLICABLE))
        if bad.any():
            problems.append(f"{who}_citations_ok has {bad.sum()} value(s) other than {'/'.join(CITATIONS)}")
    if problems:
        raise GradingError("; ".join(problems))
    if "final" not in graders:
        disagree = (df["grader1_accuracy"] != df["grader2_accuracy"]) | (
            df["needs_citations"] & (df["grader1_citations_ok"] != df["grader2_citations_ok"]))
        if disagree.any():
            raise GradingError(f"the two graders disagree on {disagree.sum()} row(s): add the columns "
                               "final_accuracy and final_citations_ok with the grades agreed after discussion")
    dup = df.duplicated(["id", "system"])
    if dup.any():
        raise GradingError(f"{dup.sum()} duplicated (id, system) row(s)")


def _share(k: int, n: int) -> dict:
    low, high = metrics.wilson(k, n)
    return {"k": k, "n": n, "share": round(k / n, 4) if n else None, "ci95": [round(low, 4), round(high, 4)]}


def _agreement(a: pd.Series, b: pd.Series) -> dict:
    if a.empty:
        return {"n": 0, "raw_agreement": None, "kappa": None}
    return {"n": int(len(a)), "raw_agreement": round(float((a == b).mean()), 4),
            "kappa": round(metrics.cohen_kappa(list(a), list(b)), 4)}


def score(df: pd.DataFrame) -> dict:
    final = "final" if "final_accuracy" in df.columns else "grader1"
    out: dict = {"grades_used": "final (after discussion)" if final == "final" else "grader 1 = grader 2",
                 "systems": {}}
    for system in SYSTEMS:
        rows = df[df["system"] == system]
        if rows.empty:
            continue
        acc = rows[f"{final}_accuracy"]
        ans, unans = rows["answerable"], ~rows["answerable"]
        cited = rows[rows["needs_citations"]]
        res = {
            "answerable": int(ans.sum()), "unanswerable": int(unans.sum()),
            "correct": _share(int((acc[ans] == "correct").sum()), int(ans.sum())),
            "correct_or_partial": _share(int(acc[ans].isin(("correct", "partial")).sum()), int(ans.sum())),
            "false_refusals": {"k": int((rows["refused"] & ans).sum()), "n": int(ans.sum())},
            "correct_refusals": {"k": int((acc[unans] == "correct").sum()), "n": int(unans.sum())},
            "invented_on_unanswerable": {"k": int((acc[unans] == "wrong").sum()), "n": int(unans.sum())},
            "errors": int(rows["error"].sum()),
        }
        if system == "rag":
            res["citations_ok"] = _share(int((cited[f"{final}_citations_ok"] == "yes").sum()), len(cited))
        out["systems"][system] = res
    cit = df[df["needs_citations"]]
    out["agreement_before_discussion"] = {
        "accuracy": _agreement(df["grader1_accuracy"], df["grader2_accuracy"]),
        "citations_ok": _agreement(cit["grader1_citations_ok"], cit["grader2_citations_ok"]),
    }
    return out


def _pct(d: dict) -> str:
    if d["share"] is None:
        return "n/a"
    lo, hi = d["ci95"]
    return f"{d['share']:.0%} ({d['k']}/{d['n']}; 95% CI {lo:.0%} to {hi:.0%})"


def to_markdown(res: dict) -> str:
    systems = [s for s in SYSTEMS if s in res["systems"]]
    names = {"rag": "RAG", "no_rag": "no-RAG (LLM alone)"}
    lines = ["# Human grading of the RAG test answers", "",
             f"Generated by `python -m rag.score_grading` from `rag/grading/grading_sheet.csv`. "
             f"Grades used: {res['grades_used']}. Rubric: `rag/grading/rubric.md`.", "",
             "| | " + " | ".join(names[s] for s in systems) + " |", "|---|" + "---|" * len(systems)]

    def row(label: str, cell) -> None:
        lines.append(f"| {label} | " + " | ".join(cell(res["systems"][s]) for s in systems) + " |")

    row("Correct (answerable)", lambda r: _pct(r["correct"]))
    row("Correct or partial (answerable)", lambda r: _pct(r["correct_or_partial"]))
    row("False refusals (answerable)", lambda r: f"{r['false_refusals']['k']}/{r['false_refusals']['n']}")
    row("Correct refusals (unanswerable)", lambda r: f"{r['correct_refusals']['k']}/{r['correct_refusals']['n']}")
    row("Made-up answers (unanswerable)",
        lambda r: f"{r['invented_on_unanswerable']['k']}/{r['invented_on_unanswerable']['n']}")
    row("Citations correct (answered)", lambda r: _pct(r["citations_ok"]) if "citations_ok" in r else "n/a")
    row("LLM errors", lambda r: str(r["errors"]))
    agree = res["agreement_before_discussion"]
    lines += ["", "Agreement between the two graders, before discussion:", ""]
    for key, label in (("accuracy", "accuracy (all rows)"), ("citations_ok", "citations_ok (answered RAG rows)")):
        a = agree[key]
        lines.append(f"- {label}: n = {a['n']}, raw agreement "
                     + (f"{a['raw_agreement']:.0%}, Cohen's kappa {a['kappa']:.2f}" if a["n"] else "n/a"))
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sheet", type=Path, default=config.GRADING_SHEET_FILE)
    parser.add_argument("--out-dir", type=Path, default=config.RESULTS_DIR)
    args = parser.parse_args(argv)
    try:
        res = score(load_sheet(args.sheet))
    except GradingError as error:
        print(f"Cannot score the grading sheet: {error}.", file=sys.stderr)
        return 1
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / RESULTS_JSON.name).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    md = to_markdown(res)
    (args.out_dir / RESULTS_MD.name).write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
