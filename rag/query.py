"""Step A of query understanding: deterministic filters and refusals read from the question (no LLM).

    calendar = Calendar.from_passages(passages)
    plan = understand("What did the ECB decide in October 2026?", "All", calendar)

- Banks: the bank filter of answer() ("Fed" / "ECB"); with "All", the banks the question names (Fed, FOMC,
  Federal Reserve; ECB, European Central Bank, Governing Council), or both.
- Dates, first match wins: "October 2026" -> the meetings held that month (a meeting ending on the 1st or
  2nd also counts for the month before: the Fed met on 31 January - 1 February 2023); several months -> a
  comparison, one group per month; a period ("late 2024", "mid-2024", "spring 2025", "Q3 2024", "first half
  of 2023") -> the meetings of its months; a bare year ("in 2023") -> that year's meetings; "latest / most
  recent" -> the latest meeting of each bank.
- Refusals, kept few and simple (their false refusals are measured on the dev set): another central bank
  and neither the Fed nor the ECB; every date after (or before) the corpus; a month without a meeting;
  personal investment advice. Forecasts are left to the answer prompt.
- Reported views (added after the test run): a question about what a document said, projected or expected
  ("what did the ECB project for 2027 inflation?", "according to the September 2024 statement, what will
  inflation average in 2025?") is not a forecast. The forecast refusal is skipped, and when every year it
  names is after the corpus, the meetings of the latest corpus year are searched (the latest projections).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from rag import config
from rag.corpus import MONTH_NAMES, format_date

BANK_PATTERNS = {
    "fed": re.compile(r"\b(fed|federal reserve|fomc|federal open market committee|powell)\b", re.IGNORECASE),
    "ecb": re.compile(r"\b(ecb|european central bank|governing council|lagarde|euro area|eurosystem)\b",
                      re.IGNORECASE),
}
OTHER_BANKS = re.compile(r"\b(bank of england|boe|bank of japan|boj|swiss national bank|snb|bank of canada|"
                         r"reserve bank of australia|rba|reserve bank of new zealand|rbnz|people's bank of china|"
                         r"pboc|riksbank|norges bank|reserve bank of india|rbi|bank of korea|banco de m[eé]xico)\b",
                         re.IGNORECASE)
ADVICE = re.compile(r"\b(should (i|we)|is (it|now) a good time to|my (portfolio|savings|investments?|mortgage|money)|"
                    r"investment advice|financial advice)\b", re.IGNORECASE)
# Future tense about the bank or the economy. "At its next meeting" alone is not enough: "what did the Fed
# decide at its next meeting after March 2023?" is answerable.
_BANK_SUBJECT = r"(the )?(ecb|fed|fomc|federal reserve|governing council|central bank|bank|committee)"
FORECAST = re.compile(rf"\b(what will|will {_BANK_SUBJECT}\b|will (inflation|unemployment|growth|gdp|wages|prices|"
                      rf"(interest )?rates|the (deposit facility|policy|federal funds|key interest) rates?)\b|"
                      rf"(is|are) {_BANK_SUBJECT} (going|likely|expected|set) to\b)", re.IGNORECASE)
# What a document said about the future: "did ... project / expect ...", "according to the ... statement".
# A bare "projection" is not enough: "what will the projection be?" stays a forecast.
REPORTED = re.compile(r"\bdid\b.{0,60}?\b(say|project|expect|forecast|see|state|note)\b|"
                      r"\baccording to\b.{0,60}?\b(statement|minutes|account)s?\b", re.IGNORECASE)
RETROSPECTIVE = re.compile(r"\b(after|following|since) (the|its|their) (\S+ ){0,3}(meeting|decision|statement)\b",
                           re.IGNORECASE)
LATEST = re.compile(r"\b(latest|most recent|newest|last (policy |monetary policy )?(meeting|statement|decision|"
                    r"minutes|account))\b", re.IGNORECASE)
MONTH_RE = "|".join(f"{m[:3]}(?:{m[3:]})?" if len(m) > 3 else m for m in MONTH_NAMES) + "|sept"
MONTH_YEAR = re.compile(rf"\b({MONTH_RE})\.?\s+(?:\d{{1,2}}(?:st|nd|rd|th)?,?\s+)?(20\d\d)\b", re.IGNORECASE)
YEAR = re.compile(r"\b(20\d\d)\b")
PERIOD_MONTHS = {"early": (1, 4), "beginning of": (1, 4), "mid": (5, 8), "middle of": (5, 8), "late": (9, 12),
                 "end of": (10, 12), "spring": (3, 5), "summer": (6, 8), "autumn": (9, 11), "fall": (9, 11),
                 "first half of": (1, 6), "second half of": (7, 12), "q1": (1, 3), "q2": (4, 6), "q3": (7, 9),
                 "q4": (10, 12), "first quarter of": (1, 3), "second quarter of": (4, 6),
                 "third quarter of": (7, 9), "fourth quarter of": (10, 12)}
PERIOD = re.compile(r"\b(" + "|".join(k.replace(" ", r"\s+") for k in PERIOD_MONTHS) + r")[\s-]*(20\d\d)\b",
                    re.IGNORECASE)
BANK_LABELS = {"fed": "the Fed", "ecb": "the ECB"}


@dataclass(frozen=True)
class Calendar:
    meetings: dict[str, list[str]]      # bank -> sorted meeting dates (non-meeting documents excluded)

    @classmethod
    def from_passages(cls, passages: pd.DataFrame) -> Calendar:
        rows = passages[passages["is_meeting"]]
        return cls({bank: sorted(group["meeting_date"].unique()) for bank, group in rows.groupby("bank")})

    def next_meeting(self, bank: str, after: str) -> str | None:
        return next((d for d in self.meetings[bank] if d > after), None)

    def in_month(self, bank: str, year: int, month: int) -> list[str]:
        """Meetings held that month, including one that ended on the 1st or 2nd of the next month."""
        nxt = (year + month // 12, month % 12 + 1)
        return [d for d in self.meetings[bank] if (int(d[:4]), int(d[5:7])) == (year, month)
                or ((int(d[:4]), int(d[5:7])) == nxt and int(d[8:]) <= 2)]


@dataclass(frozen=True)
class QueryPlan:
    banks: tuple[str, ...]
    groups: tuple[tuple[str, ...], ...] = ()   # () = no date filter; one group of meeting dates per compared date
    refusal: str | None = None                  # shown to the user; None = search
    notes: tuple[str, ...] = field(default=())  # what was detected, for the debug trace


def month_number(token: str) -> int:
    token = token.lower().rstrip(".")
    return 9 if token == "sept" else next(i for i, m in enumerate(MONTH_NAMES, 1) if m.lower().startswith(token[:3]))


def month_spans(question: str, periods: bool = True) -> tuple[list[list[tuple[int, int]]], str]:
    """The (year, month) list of each date the question names: months first, else periods."""
    months = sorted({(int(y), month_number(m)) for m, y in MONTH_YEAR.findall(question)})
    if months:
        return [[ym] for ym in months], "months"
    spans = []
    for key, year in (PERIOD.findall(question) if periods else []):
        start, end = PERIOD_MONTHS[" ".join(key.lower().split())]
        spans.append([(int(year), m) for m in range(start, end + 1)])
    return spans, "periods" if spans else ""


def with_next_meetings(groups: list[tuple[str, ...]], banks: tuple[str, ...], calendar: Calendar) -> list[tuple]:
    """Each group plus, for each bank, the meeting after its last meeting in the group: a period or a meeting
    is reviewed in the documents of the following meeting (the Fed's June minutes review markets since May)."""
    out = []
    for group in groups:
        extra = set()
        for b in banks:
            held = [d for d in group if d in set(calendar.meetings[b])]
            nxt = calendar.next_meeting(b, max(held)) if held else None
            if nxt:
                extra.add(nxt)
        out.append(tuple(sorted(set(group) | extra)))
    return out


def understand(question: str, bank: str, calendar: Calendar, periods: bool = True, forecast: bool | None = None,
               next_meeting: bool | None = None) -> QueryPlan:
    """forecast / next_meeting default to config.STEP_A_FORECAST / config.STEP_A_NEXT_MEETING."""
    forecast = config.STEP_A_FORECAST if forecast is None else forecast
    next_meeting = config.STEP_A_NEXT_MEETING if next_meeting is None else next_meeting
    named = tuple(b for b, pattern in BANK_PATTERNS.items() if pattern.search(question))
    banks = (bank.lower(),) if bank.lower() in ("fed", "ecb") else (named or ("ecb", "fed"))
    notes = [f"banks {', '.join(banks)}" + (" (from the question)" if bank.lower() == "all" and named else "")]

    other = OTHER_BANKS.search(question)
    if other and not named:
        return QueryPlan(banks, refusal=f"I can only answer from Federal Reserve and ECB documents; "
                                        f"{other.group(0)} is not covered.", notes=(*notes, "other bank"))
    if ADVICE.search(question):
        return QueryPlan(banks, refusal="I cannot give investment or financial advice. I can tell you what the Fed "
                                        "and the ECB said in their documents.", notes=(*notes, "advice"))
    reported = bool(REPORTED.search(question))
    if forecast and FORECAST.search(question):
        if reported:
            notes.append("forecast phrasing about a reported view: searched")
        else:
            return QueryPlan(banks, refusal="I do not make forecasts. I can tell you what the Fed and the ECB said "
                                            "in their documents, including their own projections.",
                             notes=(*notes, "forecast"))

    first = min(calendar.meetings[b][0] for b in banks)
    last = max(calendar.meetings[b][-1] for b in banks)
    spans, kind = month_spans(question, periods)
    if spans:
        last_month, first_month = (int(last[:4]), int(last[5:7])), (int(first[:4]), int(first[5:7]))
        inside = [kept for kept in ([ym for ym in span if ym <= last_month] for span in spans) if kept]
        if not inside:
            return QueryPlan(banks, refusal=after_corpus(banks, calendar), notes=(*notes, "date after the corpus"))
        if all(max(span) < first_month for span in inside):
            return QueryPlan(banks, refusal=before_corpus(first), notes=(*notes, "date before the corpus"))
        groups = []
        for span in inside:
            dates = sorted({d for b in banks for y, m in span for d in calendar.in_month(b, y, m)})
            if dates:
                groups.append(tuple(dates))
            elif len(inside) == 1 and kind == "months":
                (y, m), who = span[0], " or ".join(BANK_LABELS[b] for b in banks)
                return QueryPlan(banks, refusal=f"There was no monetary policy meeting of {who} in "
                                                f"{MONTH_NAMES[m - 1]} {y}.", notes=(*notes, "month without meeting"))
        spans_note = [(s[0], s[-1]) if len(s) > 1 else s[0] for s in inside]
        if next_meeting and groups and (kind == "periods" or RETROSPECTIVE.search(question)):
            groups, notes = with_next_meetings(groups, banks, calendar), [*notes, "next meeting added"]
        return QueryPlan(banks, tuple(groups), notes=(*notes, f"{kind} {spans_note}"))

    years = sorted({int(y) for y in YEAR.findall(question)})
    if years:
        inside = [y for y in years if int(first[:4]) <= y <= int(last[:4])]
        if not inside and reported and years[0] > int(last[:4]):
            # "What did the ECB project for 2027?": the projections are in the latest year's documents.
            inside, notes = [int(last[:4])], [*notes, f"years {years[0]}-{years[-1]} after the corpus: latest year"]
        if not inside:
            refusal = after_corpus(banks, calendar) if years[0] > int(last[:4]) else before_corpus(first)
            return QueryPlan(banks, refusal=refusal, notes=(*notes, "year outside the corpus"))
        dates = tuple(d for b in banks for d in calendar.meetings[b] if inside[0] <= int(d[:4]) <= inside[-1])
        return QueryPlan(banks, (tuple(sorted(set(dates))),), notes=(*notes, f"years {inside[0]}-{inside[-1]}"))

    if LATEST.search(question):
        dates = tuple(sorted(calendar.meetings[b][-1] for b in banks))
        return QueryPlan(banks, (dates,), notes=(*notes, "latest meeting"))
    return QueryPlan(banks, notes=tuple(notes))


def after_corpus(banks: tuple[str, ...], calendar: Calendar) -> str:
    covered = "; ".join(f"{BANK_LABELS[b]} up to {format_date(calendar.meetings[b][-1])}" for b in banks)
    return f"That date is after the documents I have ({covered}), and I do not make forecasts."


def before_corpus(first: str) -> str:
    return f"My documents start with the meeting of {format_date(first)}; that date is earlier."
