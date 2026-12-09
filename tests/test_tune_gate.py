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


def test_end_to_end_counts_step_a_gate_and_llm_refusals():
    rows = [{"set": "dev", "answerable": True, "step_a_refusal": False, "best": 0.9, "llm_refused": False},
            {"set": "dev", "answerable": True, "step_a_refusal": False, "best": 0.3, "llm_refused": False},
            {"set": "dev", "answerable": False, "step_a_refusal": True, "best": None, "llm_refused": None},
            {"set": "dev", "answerable": False, "step_a_refusal": False, "best": 0.95, "llm_refused": True}]
    out = tune_gate.end_to_end(rows, 0.5)
    assert out["dev"] == {"traps_refused": "2/2", "answerable_refused": "1/2"}
    assert tune_gate.end_to_end(rows, 0.0)["dev"]["answerable_refused"] == "0/2"


def test_end_to_end_choice_keeps_the_floor_when_the_llm_already_refuses_the_traps():
    rows = [{"set": "tuning", "answerable": True, "step_a_refusal": False, "best": 0.95, "llm_refused": False},
            {"set": "tuning", "answerable": False, "step_a_refusal": False, "best": 0.79, "llm_refused": True},
            {"set": "dev", "answerable": True, "step_a_refusal": False, "best": 0.09, "llm_refused": False}]
    out = tune_gate.choose_end_to_end(rows)
    assert out["threshold"] == 0.045 and "safety floor" in out["rule"]
    rows[1]["llm_refused"] = False                     # now only the gate can refuse the trap
    assert tune_gate.choose_end_to_end(rows)["threshold"] == 0.87
