"""Tests for rag/score_grading.py on synthetic grading sheets (never the real one)."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from rag import score_grading
from rag.score_grading import GradingError, load_sheet, score


def sheet(tmp_path, rows: list[dict], name: str = "sheet.csv"):
    """A sheet with the columns eval_rag.py writes; question and answer text are placeholders."""
    base = {"type": "x", "question": "q", "expected": "e", "gold_doc_ids": "", "answer": "a", "error": "",
            "citations": "", "grader1_citations_ok": "", "grader2_citations_ok": "", "comment": ""}
    path = tmp_path / name
    pd.DataFrame([base | r for r in rows]).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def graded(i: int, system: str, answerable: bool, acc: str, refused: bool = False, cit: str = "",
           acc2: str | None = None, cit2: str | None = None) -> dict:
    return {"id": f"t{i}", "system": system, "answerable": answerable, "refused": refused,
            "grader1_accuracy": acc, "grader2_accuracy": acc if acc2 is None else acc2,
            "grader1_citations_ok": cit, "grader2_citations_ok": cit if cit2 is None else cit2}


def small_sheet() -> list[dict]:
    """4 answerable and 2 unanswerable questions, graded for both systems; the graders agree."""
    rag = [graded(1, "rag", True, "correct", cit="yes"), graded(2, "rag", True, "correct", cit="no"),
           graded(3, "rag", True, "partial", cit="yes"), graded(4, "rag", True, "wrong", refused=True),
           graded(5, "rag", False, "correct", refused=True), graded(6, "rag", False, "wrong", cit="no")]
    no_rag = [graded(i, "no_rag", i <= 4, g) for i, g in
              zip(range(1, 7), ("correct", "wrong", "wrong", "partial", "wrong", "wrong"))]
    return rag + no_rag


def test_scores_shares_refusals_and_citations(tmp_path):
    res = score(load_sheet(sheet(tmp_path, small_sheet())))
    rag, no_rag = res["systems"]["rag"], res["systems"]["no_rag"]
    assert (rag["correct"]["k"], rag["correct"]["n"]) == (2, 4)
    assert rag["correct_or_partial"]["k"] == 3
    assert rag["false_refusals"] == {"k": 1, "n": 4}
    assert rag["correct_refusals"] == {"k": 1, "n": 2}
    assert rag["invented_on_unanswerable"] == {"k": 1, "n": 2}
    assert (rag["citations_ok"]["k"], rag["citations_ok"]["n"]) == (2, 4)    # the 4 answered RAG rows
    assert no_rag["correct"]["k"] == 1 and no_rag["correct_or_partial"]["k"] == 2
    assert no_rag["invented_on_unanswerable"] == {"k": 2, "n": 2}
    assert "citations_ok" not in no_rag
    lo, hi = rag["correct"]["ci95"]
    assert lo < 0.5 < hi
    assert res["agreement_before_discussion"]["accuracy"]["raw_agreement"] == 1.0


def test_empty_grade_refuses_to_run(tmp_path, capsys):
    rows = small_sheet()
    rows[0]["grader2_accuracy"] = ""
    with pytest.raises(GradingError, match="grader2_accuracy is empty"):
        load_sheet(sheet(tmp_path, rows))
    assert score_grading.main(["--sheet", str(sheet(tmp_path, rows)), "--out-dir", str(tmp_path / "out")]) == 1
    assert "Cannot score" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_missing_citation_grade_on_an_answered_rag_row_refuses_to_run(tmp_path):
    rows = small_sheet()
    rows[0]["grader1_citations_ok"] = ""
    with pytest.raises(GradingError, match="citations_ok is empty"):
        load_sheet(sheet(tmp_path, rows))


def test_invalid_value_refuses_to_run(tmp_path):
    rows = small_sheet()
    rows[0]["grader1_accuracy"] = "mostly"
    with pytest.raises(GradingError, match="other than"):
        load_sheet(sheet(tmp_path, rows))


def test_disagreement_needs_final_columns(tmp_path):
    rows = small_sheet()
    rows[0] = graded(1, "rag", True, "correct", cit="yes", acc2="partial")
    with pytest.raises(GradingError, match="final_accuracy"):
        load_sheet(sheet(tmp_path, rows))
    for r in rows:
        r["final_accuracy"], r["final_citations_ok"] = r["grader1_accuracy"], r["grader1_citations_ok"]
    rows[0]["final_accuracy"] = "partial"
    res = score(load_sheet(sheet(tmp_path, rows)))
    assert res["grades_used"].startswith("final")
    assert res["systems"]["rag"]["correct"]["k"] == 1
    agree = res["agreement_before_discussion"]["accuracy"]
    assert agree["n"] == 12 and agree["raw_agreement"] == pytest.approx(11 / 12, abs=1e-4)
    assert agree["kappa"] < 1


def test_correct_refusal_and_dash_labels_score_like_the_rubric_labels(tmp_path):
    rows = small_sheet()
    plain = score(load_sheet(sheet(tmp_path, rows, "plain.csv")))
    for r in rows:
        if not r["answerable"] and r["grader1_accuracy"] == "correct":
            r["grader1_accuracy"] = r["grader2_accuracy"] = "correct_refusal"
        if r["system"] == "rag" and r["refused"]:
            r["grader1_citations_ok"] = "-"
    assert sum(r["grader1_accuracy"] == "correct_refusal" for r in rows) == 1
    assert score(load_sheet(sheet(tmp_path, rows, "aliases.csv"))) == plain


def test_correct_refusal_on_an_answerable_row_refuses_to_run(tmp_path):
    rows = small_sheet()
    rows[3]["grader1_accuracy"] = "correct_refusal"    # t4 is answerable: a refusal there is wrong
    with pytest.raises(GradingError, match="correct_refusal on 1 answerable"):
        load_sheet(sheet(tmp_path, rows))


def test_dash_on_an_answered_rag_row_counts_as_missing(tmp_path):
    rows = small_sheet()
    rows[0]["grader1_citations_ok"] = "-"
    with pytest.raises(GradingError, match="citations_ok is empty"):
        load_sheet(sheet(tmp_path, rows))


def test_main_writes_json_and_markdown_without_question_text(tmp_path, capsys):
    path = sheet(tmp_path, small_sheet())
    assert score_grading.main(["--sheet", str(path), "--out-dir", str(tmp_path / "out")]) == 0
    res = json.loads((tmp_path / "out" / "grading.json").read_text())
    assert res["systems"]["rag"]["correct"]["k"] == 2
    md = (tmp_path / "out" / "grading.md").read_text()
    assert "| Correct (answerable) | 50% (2/4" in md and "kappa" in md
    printed = capsys.readouterr().out
    assert "t1" not in printed and "| q" not in printed
