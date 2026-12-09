"""Tests for rag/after_refresh.py: the order of the steps and the hand-check switch."""
from __future__ import annotations

from rag import after_refresh


def names(plan):
    return [name for name, _ in plan]


def test_steps_end_with_the_single_test_run(monkeypatch):
    monkeypatch.setattr(after_refresh, "hand_check_done", lambda: False)
    plan = after_refresh.steps(skip_test=False)
    assert names(plan)[:3] == ["rebuild the index", "check the 30 questions", "check the dev gold hashes"]
    assert names(plan)[-1] == "THE SINGLE TEST RUN" and plan[-1][1][-2:] == ["rag.eval_rag", "--test"]
    assert all("--provisional" in cmd for name, cmd in plan if cmd and "eval_retrieval" in cmd)


def test_filled_hand_check_is_merged_first_and_skip_test_drops_the_test(monkeypatch):
    monkeypatch.setattr(after_refresh, "hand_check_done", lambda: True)
    plan = after_refresh.steps(skip_test=True)
    assert "merge the hand check" in names(plan) and "THE SINGLE TEST RUN" not in names(plan)
    assert not any("--provisional" in (cmd or []) for _, cmd in plan)


def test_dev_gold_matches_the_current_corpus():
    assert after_refresh.dev_gold_mismatches() == 0
