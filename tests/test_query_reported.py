"""Step A: questions about what a document projected are searched, real forecasts are still refused.

Post-test change (after the frozen run at tag part-b-frozen): see report/part_b.md, section 4.
"""
from __future__ import annotations

import pytest

from rag.query import Calendar, understand

CAL = Calendar({"fed": ["2024-09-18", "2025-12-10", "2026-10-28", "2026-12-09"],
                "ecb": ["2024-09-12", "2025-12-18", "2026-09-10", "2026-10-29"]})


def plan(question: str, bank: str = "All"):
    """The production rules (forecast and next-meeting rules on)."""
    return understand(question, bank, CAL, forecast=True, next_meeting=True)


@pytest.mark.parametrize("question, bank", [
    ("What did the ECB project for 2027 inflation?", "ECB"),
    ("What did the Fed expect for growth in 2027?", "Fed"),
    ("According to the ECB's September 2024 statement, what will inflation average in 2025?", "All"),
])
def test_questions_about_published_projections_are_searched(question, bank):
    assert plan(question, bank).refusal is None


def test_a_later_year_searches_the_meetings_of_the_latest_corpus_year():
    assert plan("What did the ECB project for 2027 inflation?", "ECB").groups == (("2026-09-10", "2026-10-29"),)
    assert plan("What did the Fed expect for growth in 2027?", "Fed").groups == (("2026-10-28", "2026-12-09"),)


def test_according_to_a_dated_statement_searches_that_meeting():
    groups = plan("According to the ECB's September 2024 statement, what will inflation average in 2025?").groups
    assert groups == (("2024-09-12",),)


@pytest.mark.parametrize("question, bank", [
    ("What will the ECB do at its next meeting?", "All"),
    ("Will the Fed cut rates in 2028?", "All"),
    ("What did the Fed decide at its March 2028 meeting?", "All"),
    ("What will the projection be for 2027?", "ECB"),
])
def test_forecasts_and_dates_after_the_corpus_are_still_refused(question, bank):
    assert plan(question, bank).refusal is not None
