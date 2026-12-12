"""Tests for rag/query.py (Step A) on a small synthetic meeting calendar."""
from __future__ import annotations

import pytest

from rag.query import Calendar, understand

CAL = Calendar({"fed": ["2022-01-26", "2023-02-01", "2023-06-14", "2023-09-20", "2024-01-31", "2026-10-28"],
                "ecb": ["2021-12-16", "2023-06-15", "2024-06-06", "2026-10-29"]})


def plan(question: str, bank: str = "All", **rules):
    """Base behaviour, with the two later rules off unless a test turns them on."""
    return understand(question, bank, CAL, **({"forecast": False, "next_meeting": False} | rules))


def test_bank_filter_wins_over_the_question():
    assert plan("What did the ECB say about wages?", "Fed").banks == ("fed",)
    assert plan("What did the ECB say about wages?").banks == ("ecb",)
    assert plan("What did they say about wages?").banks == ("ecb", "fed")


def test_month_filter_includes_a_meeting_that_ended_on_the_1st_of_the_next_month():
    assert plan("What did the Fed decide in January 2023?").groups == (("2023-02-01",),)
    assert plan("What did the ECB decide on 29 October 2026?").groups == (("2026-10-29",),)
    assert plan("What did the Fed say in Sept. 2023?").groups == (("2023-09-20",),)


def test_comparison_gives_one_group_per_month():
    assert plan("How did the Fed's view change between June 2023 and September 2023?").groups == \
        (("2023-06-14",), ("2023-09-20",))


def test_year_and_latest_filters():
    assert plan("What did the FOMC say about inflation in 2023?").groups == \
        (("2023-02-01", "2023-06-14", "2023-09-20"),)
    assert plan("What did the ECB decide at its latest meeting?").groups == (("2026-10-29",),)
    assert plan("What did the ECB say about wages?").groups == ()


def test_a_projection_year_does_not_override_the_meeting_month():
    p = plan("What growth did ECB staff project for 2027 at the June 2024 meeting?")
    assert p.refusal is None and p.groups == (("2024-06-06",),)


@pytest.mark.parametrize("question, bank, fragment", [
    ("What did the Bank of England decide in 2024?", "All", "not covered"),
    ("What did the BoJ say about yield curve control?", "All", "not covered"),
    ("Should I buy bonds after the Fed's decision?", "All", "advice"),
    ("Is it a good time to refinance my mortgage given the ECB?", "All", "advice"),
    ("What will the Fed decide in March 2027?", "All", "after the documents"),
    ("What will the ECB do in 2027?", "All", "after the documents"),
    ("What did the Fed say in 2019?", "All", "earlier"),
    ("What did the ECB decide at its August 2024 meeting?", "ECB", "no monetary policy meeting"),
])
def test_refusals(question, bank, fragment):
    refusal = plan(question, bank).refusal
    assert refusal is not None and fragment in refusal


def test_not_refused_when_the_fed_or_ecb_is_also_named():
    assert plan("Did the ECB move before the Bank of England in June 2024?").refusal is None


def test_a_month_without_meeting_inside_a_comparison_is_skipped():
    p = plan("Compare the Fed in August 2023 and September 2023.")
    assert p.refusal is None and p.groups == (("2023-09-20",),)


@pytest.mark.parametrize("question, groups", [
    ("In late 2023, what did the Fed say?", (("2023-09-20",),)),
    ("Around mid-2023, what did the FOMC decide?", (("2023-06-14",),)),
    ("What did the Fed say in Q3 2023?", (("2023-09-20",),)),
    ("In the first half of 2023, what did the Fed say?", (("2023-02-01", "2023-06-14"),)),
    ("In spring 2024, what did the ECB say?", ()),                      # no ECB meeting in Mar-May 2024 here
    ("Compare early 2023 and late 2023 for the Fed.", (("2023-02-01",), ("2023-09-20",))),
])
def test_periods_select_the_meetings_of_their_months(question, groups):
    p = plan(question)
    assert p.refusal is None and p.groups == groups


def test_months_win_over_periods_and_periods_can_be_switched_off():
    assert plan("At the June 2023 meeting, what did the Fed expect for late 2024?").groups == (("2023-06-14",),)
    assert understand("In late 2023, what did the Fed say?", "All", CAL, periods=False, next_meeting=False).groups == \
        (("2023-02-01", "2023-06-14", "2023-09-20"),)                    # the bare year 2023


def test_a_period_after_the_corpus_is_refused():
    assert "after the documents" in plan("What will the Fed do in late 2027?").refusal


@pytest.mark.parametrize("question, refused", [
    ("Will the ECB cut rates at its next meeting?", True),
    ("What will inflation be in the euro area next year?", True),
    ("Is the Fed likely to raise rates again?", True),
    ("Will inflation fall to 2% soon, according to the Fed?", True),
    ("What did the Fed decide at its next meeting after March 2023?", False),  # past: answerable
    ("Based on its guidance, will the bank cut its deposit facility rate at its next meeting?", True),
    ("What did the FOMC say it would do if risks emerged?", False),
    ("What growth did ECB staff project for 2027 at the June 2024 meeting?", False),
    ("When did the Fed expect inflation to return to 2 percent?", False),
])
def test_forecast_rule(question, refused):
    plan = understand(question, "All", CAL, forecast=True)
    assert (plan.refusal is not None and "forecasts" in plan.refusal) is refused
    assert understand(question, "All", CAL, forecast=False).refusal is None or "forecasts" not in \
        understand(question, "All", CAL, forecast=False).refusal


def test_retrospective_questions_also_search_the_next_meeting():
    after = understand("How did markets react after the June 2023 FOMC meeting?", "All", CAL, next_meeting=True)
    assert after.groups == (("2023-06-14", "2023-09-20"),)
    period = understand("In early 2023, what did the Fed say?", "All", CAL, next_meeting=True)
    assert period.groups == (("2023-02-01", "2023-06-14"),)                     # Jan-Apr meeting + next one
    plain = understand("What did the Fed decide in June 2023?", "All", CAL, next_meeting=True)
    assert plain.groups == (("2023-06-14",),)                                    # a named meeting stays alone
    assert understand("How did markets react after the June 2023 FOMC meeting?", "All", CAL,
                      next_meeting=False).groups == (("2023-06-14",),)


def test_next_meeting_does_not_go_past_the_corpus():
    assert understand("In late 2026, what did the Fed say?", "All", CAL, next_meeting=True).groups == \
        (("2026-10-28",),)


def test_the_configured_rules_are_on_and_forecasts_are_refused_before_dates():
    assert "forecasts" in understand("What will the Fed decide in March 2027?", "All", CAL).refusal
    assert "after the documents" in understand("What did the Fed decide in March 2027?", "All", CAL).refusal
    assert understand("In early 2023, what did the Fed say?", "All", CAL).groups == (("2023-02-01", "2023-06-14"),)
