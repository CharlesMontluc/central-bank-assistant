"""Tests for rag/check_questions.py: schema and gold checks, and that no question text is ever printed."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from rag import check_questions, config, corpus

ROOT = Path(__file__).resolve().parents[1]
DOCS = {doc.doc_id: doc for doc in corpus.load_documents()}
STATEMENT = "ecb_statement_20261029"
PREVIOUS = "ecb_statement_20260723"


def gold(doc_id: str, n: int) -> dict:
    return {"doc_id": doc_id, "paragraph": n, "hash": corpus.text_hash(dict(DOCS[doc_id].paragraphs)[n])}


INDEXED = {(STATEMENT, 3), (PREVIOUS, 3)}


def entry(**changes) -> dict:
    base = {"id": "t01", "set": "test", "bank": "All", "type": "fact", "question": "Q?", "answerable": True,
            "expected": "A.", "gold_doc_ids": [STATEMENT], "gold_paragraphs": [gold(STATEMENT, 3)]}
    return base | changes


def test_template_has_30_empty_slots_and_no_error():
    template = json.loads((config.INDEX_DIR / "questions_template.json").read_text()) \
        if (config.INDEX_DIR / "questions_template.json").exists() else \
        [{**entry(id=f"x{i}", set=s, question="", answerable=None, expected="", gold_doc_ids=[], gold_paragraphs=[])}
         for i, s in enumerate(["test"] * 20 + ["tuning"] * 10)]
    result = check_questions.check(template, DOCS, INDEXED)
    assert result["errors"] == [] and len(result["empty_slots"]) == 30


def test_valid_entry_passes():
    assert check_questions.entry_errors(entry(), DOCS, INDEXED) == []


@pytest.mark.parametrize("changes, message", [
    ({"gold_paragraphs": [gold(STATEMENT, 3) | {"hash": "000000000000"}]}, "hash differs"),
    ({"gold_paragraphs": [gold(STATEMENT, 4)]}, "dropped at build time"),
    ({"gold_paragraphs": [{"doc_id": STATEMENT, "paragraph": 999, "hash": "x"}]}, "does not exist"),
    ({"gold_doc_ids": [STATEMENT, PREVIOUS]}, "gold_doc_ids must list exactly"),
    ({"type": "comparison"}, "two meetings"),
    ({"answerable": False, "type": "forecast"}, "unanswerable but has gold"),
    ({"answerable": False, "type": "fact", "gold_doc_ids": [], "gold_paragraphs": []}, "unanswerable question"),
    ({"bank": "fed"}, "bank must be"),
    ({"expected": " "}, "expected is empty"),
])
def test_entry_errors(changes, message):
    assert any(message in error for error in check_questions.entry_errors(entry(**changes), DOCS, INDEXED))


def test_comparison_with_two_meetings_passes():
    e = entry(type="comparison", gold_doc_ids=[STATEMENT, PREVIOUS],
              gold_paragraphs=[gold(STATEMENT, 3), gold(PREVIOUS, 3)])
    assert check_questions.entry_errors(e, DOCS, INDEXED) == []


def test_full_test_set_needs_each_trap_type_once():
    answerable = [entry(id=f"t{i:02d}") for i in range(1, 16)]
    traps = [entry(id=f"t{i:02d}", answerable=False, type=t, gold_doc_ids=[], gold_paragraphs=[])
             for i, t in zip(range(16, 21), ["forecast", "forecast", "other_bank", "advice", "after_corpus"])]
    tuning = [entry(id=f"u{i:02d}", set="tuning") for i in range(1, 11)]
    errors = check_questions.check(answerable + traps + tuning, DOCS, INDEXED)["errors"]
    assert errors == ["test set has no 'absent_topic' trap"]


@pytest.mark.skipif(not (config.INDEX_DIR / config.PASSAGES_FILE).exists(), reason="needs the built index")
def test_command_line_never_prints_question_or_expected_text(tmp_path):
    secret_q, secret_a = "ZZQUESTIONSECRET what did the ECB say?", "ZZANSWERSECRET rates unchanged"
    path = tmp_path / "questions.json"
    path.write_text(json.dumps([entry(question=secret_q, expected=secret_a, bank="bad")]))
    result = subprocess.run([sys.executable, "-m", "rag.check_questions", str(path)], cwd=ROOT,
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 1
    assert "bank must be" in result.stdout
    assert "ZZQUESTIONSECRET" not in result.stdout + result.stderr
    assert "ZZANSWERSECRET" not in result.stdout + result.stderr
