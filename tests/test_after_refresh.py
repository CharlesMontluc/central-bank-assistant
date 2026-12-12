"""Tests for rag/after_refresh.py: the order of the steps, the hand-check switch and the document check."""
from __future__ import annotations

import pandas as pd
import pytest

from rag import after_refresh


def names(plan):
    return [name for name, _ in plan]


def test_steps_end_with_the_single_test_run(monkeypatch):
    monkeypatch.setattr(after_refresh, "hand_check_done", lambda: False)
    plan = after_refresh.steps(skip_test=False)
    assert names(plan)[:4] == ["compare the new corpus with the current index", "rebuild the index",
                               "check the 30 questions", "check the dev gold hashes"]
    assert names(plan)[-1] == "THE SINGLE TEST RUN" and plan[-1][1][-2:] == ["rag.eval_rag", "--test"]
    assert all("--provisional" in cmd for name, cmd in plan if cmd and "eval_retrieval" in cmd)


def test_filled_hand_check_is_merged_first_and_skip_test_drops_the_test(monkeypatch):
    monkeypatch.setattr(after_refresh, "hand_check_done", lambda: True)
    plan = after_refresh.steps(skip_test=True)
    assert "merge the hand check" in names(plan) and "THE SINGLE TEST RUN" not in names(plan)
    assert not any("--provisional" in (cmd or []) for _, cmd in plan)


def test_dev_gold_matches_the_current_corpus():
    assert after_refresh.dev_gold_mismatches() == 0


def docs(*ids: str) -> pd.DataFrame:
    """doc_ids like "fed_statement_20261028" -> (doc_id, bank, doc_type) rows."""
    return pd.DataFrame([(i, *i.split("_")[:2]) for i in ids], columns=["doc_id", "bank", "doc_type"])


def test_compare_documents_counts_per_bank_and_type_and_lists_missing_and_new():
    old = docs("fed_statement_20261028", "fed_minutes_20261028", "ecb_statement_20261029")
    new = docs("fed_statement_20261028", "fed_minutes_20261028", "fed_statement_20261209")
    table, missing, added = after_refresh.compare_documents(old, new)
    assert missing == ["ecb_statement_20261029"] and added == ["fed_statement_20261209"]
    assert table.loc["ecb/statement"].tolist() == [1, 0, -1]          # before, after, change
    assert table.loc["fed/statement"].tolist() == [1, 2, 1]
    assert table.loc["total"].tolist() == [3, 3, 0]


def test_a_missing_document_stops_before_the_rebuild(monkeypatch, capsys):
    monkeypatch.setattr(after_refresh, "hand_check_done", lambda: True)
    monkeypatch.setattr(after_refresh, "index_documents", lambda: docs("fed_minutes_20261028", "ecb_account_20261029"))
    monkeypatch.setattr(after_refresh, "corpus_documents", lambda: docs("fed_minutes_20261028"))
    commands = []
    monkeypatch.setattr(after_refresh.subprocess, "run", lambda command, **kw: commands.append(command))
    monkeypatch.setattr("sys.argv", ["after_refresh", "--skip-test"])
    with pytest.raises(SystemExit, match="1 document.*ecb_account_20261029.*not rebuilt"):
        after_refresh.main()
    assert commands == []                                              # the old index is untouched
    out = capsys.readouterr().out
    assert "before" in out and "ecb/account" in out


def test_no_old_index_means_nothing_to_compare(monkeypatch, capsys):
    monkeypatch.setattr(after_refresh, "index_documents", lambda: None)
    after_refresh.check_documents()
    assert "nothing to compare" in capsys.readouterr().out


def test_the_current_index_has_every_document_of_the_corpus():
    old = after_refresh.index_documents()
    if old is None:
        pytest.skip("no index built")
    table, missing, added = after_refresh.compare_documents(old, after_refresh.corpus_documents())
    assert missing == [] and added == [] and (table["change"] == 0).all()
