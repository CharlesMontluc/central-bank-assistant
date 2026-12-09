"""Tests for the threshold rule of rag/tune_gate.py."""
from __future__ import annotations

from rag import tune_gate


def test_candidates_are_midpoints():
    assert tune_gate.candidates([0.2, 0.6, 0.2]) == [0.0, 0.4]


def test_separating_threshold_is_chosen():
    out = tune_gate.choose_threshold(answerable=[0.8, 0.9, 0.95], unanswerable=[0.01, 0.3], floor_from=[0.8])
    assert out["threshold"] == 0.55 and out["gain"] == 2


def test_ties_take_the_lowest_threshold():
    out = tune_gate.choose_threshold(answerable=[0.9], unanswerable=[0.1], floor_from=[0.9])
    assert out["threshold"] == 0.5 and out["gain"] == 1          # 0.5 is the only separating midpoint
    out = tune_gate.choose_threshold(answerable=[0.9, 0.95], unanswerable=[0.1, 0.12], floor_from=[0.9])
    assert out["threshold"] == 0.51                              # refuses both traps; lowest of the best


def test_no_separation_keeps_a_safety_floor():
    out = tune_gate.choose_threshold(answerable=[0.3, 0.9], unanswerable=[0.99], floor_from=[0.3, 0.09])
    assert out["threshold"] == 0.045 and out["gain"] == 0 and "safety floor" in out["rule"]
