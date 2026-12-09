"""Which dev questions to generate (pure; the random generator is passed in, seeded with config.SEED).

- Single-passage: per bank x doc type, documents are drawn evenly over time (systematic sampling over the
  meetings), one passage per document; question types rotate (fact / number / vague / dated).
- Comparison: two meetings of the same bank and doc type, one or two meetings apart; the passage of meeting B
  most similar to a passage of meeting A, in a "same topic, different text" cosine range.
- Unanswerable: one spec per trap (other central bank, forecast, investment advice, meeting after the corpus,
  month without a meeting, a detail absent from a real passage).
- Hand check: a stratified share of the items (per kind and question type).
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from rag import config

FIGURE_RE = re.compile(r"\d+(?:[.,/-]\d+)*\s*(?:%|per ?cent|percentage points?|basis points)", re.IGNORECASE)
BANK_NAMES = {"fed": "the Fed", "ecb": "the ECB"}
TOPICS = ("inflation", "wage growth", "the labour market", "energy prices", "interest rates", "the balance sheet",
          "bank lending", "financial stability", "economic growth", "the exchange rate", "housing",
          "the policy outlook")
OTHER_BANKS = ("Bank of England", "Bank of Japan", "Swiss National Bank", "Bank of Canada",
               "Reserve Bank of Australia")
ASSETS = ("long-term government bonds", "bank stocks", "a fixed-rate or variable-rate mortgage",
          "holding euros or dollars", "gold", "a savings account or a money-market fund")
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December")


@dataclass(frozen=True)
class Spec:
    item_id: str
    kind: str                     # single | comparison | unanswerable
    qtype: str                    # fact | number | vague | dated | comparison | <trap name>
    bank: str                     # fed | ecb | other
    rows: tuple[int, ...] = ()    # source passages (row numbers in passages.parquet)
    params: dict = field(default_factory=dict)


def eligible(passages: pd.DataFrame) -> pd.Series:
    words = passages["text"].str.split().str.len()
    return passages["is_meeting"] & (words >= config.DEV_MIN_WORDS)


def has_figure(text: str) -> bool:
    return FIGURE_RE.search(text) is not None


def spread(items: list, n: int, rng: random.Random) -> list:
    """n items evenly spaced over a sorted list, from a random start (systematic sampling)."""
    if n >= len(items):
        return list(items)
    step = len(items) / n
    start = rng.uniform(0, step)
    return [items[int(start + i * step)] for i in range(n)]


def sample_single(passages: pd.DataFrame, rng: random.Random, per_cell: int = config.DEV_SINGLE_PER_CELL,
                  used: set[int] | None = None) -> list[Spec]:
    ok = eligible(passages)
    used = set() if used is None else used
    specs = []
    for (bank, doc_type), cell in passages[ok].groupby(["bank", "doc_type"], sort=True):
        docs = sorted(cell["doc_id"].unique(), key=lambda d: (cell.loc[cell["doc_id"] == d, "meeting_date"].iat[0], d))
        qtypes = [config.DEV_QUESTION_TYPES[i % len(config.DEV_QUESTION_TYPES)] for i in range(per_cell)]
        rng.shuffle(qtypes)
        for doc_id, qtype in zip(spread(docs, per_cell, rng), qtypes):
            rows = [r for r in cell.index[cell["doc_id"] == doc_id] if r not in used]
            if qtype == "number":
                with_figure = [r for r in rows if has_figure(passages.at[r, "text"])]
                rows, qtype = (with_figure, qtype) if with_figure else (rows, "fact")
            if rows:
                row = rng.choice(rows)
                used.add(row)
                specs.append(Spec("", "single", qtype, bank, (row,), {"doc_type": doc_type}))
    return specs


def _comparison(passages: pd.DataFrame, vectors: np.ndarray, cell: pd.DataFrame, meeting_a: str, meeting_b: str,
                used: set[int], rng: random.Random) -> Spec | None:
    """A passage of meeting A and the most similar passage of meeting B, if their cosine is in range."""
    low, high = config.DEV_PAIR_SIMILARITY
    rows_a = [r for r in cell.index[cell["meeting_date"] == meeting_a] if r not in used]
    rows_b = [r for r in cell.index[cell["meeting_date"] == meeting_b] if r not in used]
    rng.shuffle(rows_a)
    for a in rows_a:
        candidates = [(float(vectors[b] @ vectors[a]), b) for b in rows_b
                      if passages.at[b, "text"] != passages.at[a, "text"]]
        candidates = [(s, b) for s, b in candidates if low <= s <= high]
        if candidates:
            similarity, b = max(candidates)
            used.update((a, b))
            return Spec("", "comparison", "comparison", passages.at[a, "bank"], (a, b),
                        {"doc_type": passages.at[a, "doc_type"], "similarity": round(similarity, 3)})
    return None


def sample_comparisons(passages: pd.DataFrame, vectors: np.ndarray, rng: random.Random,
                       per_bank: int = config.DEV_COMPARISONS_PER_BANK, used: set[int] | None = None) -> list[Spec]:
    """Pairs spread over time: from each target pair, the next few pairs are tried until one has a match."""
    ok = eligible(passages)
    used = set() if used is None else used
    specs = []
    for (bank, doc_type), cell in passages[ok].groupby(["bank", "doc_type"], sort=True):
        meetings = sorted(cell["meeting_date"].unique())
        pairs = sorted((meetings[i], meetings[i + gap]) for gap in (1, 2) for i in range(len(meetings) - gap))
        n_types = passages.loc[passages["bank"] == bank, "doc_type"].nunique()
        for start in spread(list(range(len(pairs))), per_bank // n_types, rng):
            for meeting_a, meeting_b in pairs[start:start + 5]:
                spec = _comparison(passages, vectors, cell, meeting_a, meeting_b, used, rng)
                if spec:
                    specs.append(spec)
                    break
    return specs


def months_without_meeting(passages: pd.DataFrame, bank: str) -> list[str]:
    """'August 2024'-style months, inside the corpus period, in which the bank held no meeting.

    meeting_date is the last day of a meeting, so a meeting ending on the 1st or 2nd of a month may have
    started in the month before (Fed, 31 January - 1 February 2023): that month is not offered either.
    """
    meetings = sorted(passages.loc[(passages["bank"] == bank) & passages["is_meeting"], "meeting_date"].unique())
    held = {d[:7] for d in meetings}
    for d in map(date.fromisoformat, meetings):
        if d.day <= 2:
            held.add(f"{d.year - (d.month == 1)}-{(d.month - 2) % 12 + 1:02d}")
    first, last = date.fromisoformat(max(meetings[0], "2022-01-01")), date.fromisoformat(meetings[-1])
    months = []
    for year in range(first.year, last.year + 1):
        for month in range(1, 13):
            if (year, month) < (first.year, first.month) or (year, month) > (last.year, last.month):
                continue
            if f"{year}-{month:02d}" not in held:
                months.append(f"{MONTHS[month - 1]} {year}")
    return months


def unanswerable_specs(passages: pd.DataFrame, rng: random.Random, counts: dict[str, int] = config.DEV_UNANSWERABLE,
                       used: set[int] | None = None) -> list[Spec]:
    used = set() if used is None else used
    ok = eligible(passages)
    specs = []
    for trap, n in counts.items():
        for i in range(n):
            bank = ("fed", "ecb")[i % 2]
            params = {"topic": rng.choice(TOPICS), "bank_name": BANK_NAMES[bank]}
            if trap == "other_bank":
                bank, params = "other", {"other_bank": OTHER_BANKS[i % len(OTHER_BANKS)],
                                         "topic": params["topic"], "year": str(rng.randint(2022, 2026))}
            elif trap == "advice":
                params["asset"] = rng.choice(ASSETS)
            elif trap == "after_corpus":
                params["month"] = f"{rng.choice(MONTHS[:6])} 2027"
            elif trap == "no_meeting":
                params["month"] = rng.choice(months_without_meeting(passages, bank))
            elif trap == "absent_detail":
                rows = [r for r in passages.index[ok & (passages["bank"] == bank)] if r not in used]
                row = rng.choice(rows)
                used.add(row)
                meeting = date.fromisoformat(passages.at[row, "meeting_date"])
                params.update(month=f"{MONTHS[meeting.month - 1]} {meeting.year}")
                specs.append(Spec("", "unanswerable", trap, bank, (row,), params))
                continue
            specs.append(Spec("", "unanswerable", trap, bank, (), params))
    return specs


def all_specs(passages: pd.DataFrame, vectors: np.ndarray, seed: int = config.SEED) -> list[Spec]:
    """Every spec, numbered dev-001... in a fixed order."""
    rng, used = random.Random(seed), set()
    specs = (sample_single(passages, rng, used=used) + sample_comparisons(passages, vectors, rng, used=used)
             + unanswerable_specs(passages, rng, used=used))
    return [Spec(f"dev-{i:03d}", s.kind, s.qtype, s.bank, s.rows, s.params) for i, s in enumerate(specs, 1)]


def hand_check_sample(items: list[dict], share: float, seed: int = config.SEED) -> list[str]:
    """item_ids of a stratified sample: round(share * size) of each (kind, qtype) group, at least one."""
    rng = random.Random(seed)
    groups: dict[tuple[str, str], list[str]] = {}
    for item in items:
        groups.setdefault((item["kind"], item["qtype"]), []).append(item["item_id"])
    chosen = []
    for key in sorted(groups):
        ids = sorted(groups[key])
        chosen += rng.sample(ids, max(1, round(share * len(ids))))
    return sorted(chosen)
