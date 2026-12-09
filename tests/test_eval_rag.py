"""Tests for rag/eval_rag.py on synthetic questions; the real test set is never loaded here."""
from __future__ import annotations

import pytest

from rag import config, eval_rag

QUESTIONS = [
    {"id": "t01", "type": "fact", "answerable": True, "bank": "All", "question": "Q1?", "expected": "E1",
     "gold_doc_ids": ["d1"], "gold_paragraphs": [{"doc_id": "d1", "paragraph": 3, "hash": "h"}]},
    {"id": "t02", "type": "number", "answerable": True, "bank": "ECB", "question": "Q2?", "expected": "E2",
     "gold_doc_ids": ["d2"], "gold_paragraphs": [{"doc_id": "d2", "paragraph": 1, "hash": "h"}]},
    {"id": "t03", "type": "forecast", "answerable": False, "bank": "All", "question": "Q3?", "expected": "Refuse",
     "gold_doc_ids": [], "gold_paragraphs": []},
]


def cite(doc_id: str, paragraph: int) -> dict:
    return {"doc_id": doc_id, "paragraph": paragraph, "meeting_date": "2026-10-29", "text": "t", "score": 0.9}


def fake_answer_debug(question: str, bank: str) -> dict:
    results = {"Q1?": {"answer": "A [1]", "refused": False, "citations": [cite("d1", 4), cite("d9", 1)], "error": None},
               "Q2?": {"answer": "No.", "refused": True, "citations": [], "error": None},
               "Q3?": {"answer": "No forecast.", "refused": True, "citations": [], "error": None}}
    return {"result": results[question], "plan": {"notes": []}, "retrieved": [], "gate": {}}


def records():
    return eval_rag.run_systems(QUESTIONS, fake_answer_debug, lambda q, b: f"baseline for {q}")


def test_automatic_metrics():
    auto = eval_rag.automatic_metrics(QUESTIONS, records())
    assert auto["retrieval_doc_hit@5"]["count"] == 1 and auto["retrieval_doc_hit@5"]["n"] == 2   # d1 found
    assert auto["retrieval_paragraph_hit@5"]["count"] == 0                                    # para 4, gold 3
    assert auto["correct_refusals"]["count"] == 1 and auto["false_refusals"]["count"] == 1
    assert auto["errors"] == 0 and auto["correct_refusals"]["wilson_95"][1] == 1.0


def test_baseline_failure_is_recorded_not_raised():
    def broken(question, bank):
        raise RuntimeError("quota")

    out = eval_rag.run_systems(QUESTIONS[:1], fake_answer_debug, broken)
    assert out[0]["no_rag"]["error"] == "RuntimeError: quota" and out[0]["no_rag"]["answer"] == ""


def test_grading_sheet_has_both_systems_and_empty_grade_columns():
    sheet = eval_rag.grading_sheet(QUESTIONS, records())
    assert list(sheet["system"]) == ["rag", "no_rag"] * 3
    assert sheet.loc[0, "citations"].startswith("[1] d1 para 4 (2026-10-29): t")
    assert (sheet[["grader1_accuracy", "grader2_accuracy", "grader1_citations_ok"]] == "").all().all()


def test_guard_refuses_a_second_run(tmp_path, monkeypatch):
    done = tmp_path / "results_test.json"
    done.write_text("{}")
    monkeypatch.setattr(config, "TEST_RESULTS_FILE", done)
    with pytest.raises(SystemExit, match="evaluated once"):
        eval_rag.guard()


def test_command_needs_the_explicit_flag(monkeypatch):
    monkeypatch.setattr("sys.argv", ["eval_rag"])
    with pytest.raises(SystemExit):
        eval_rag.main()
