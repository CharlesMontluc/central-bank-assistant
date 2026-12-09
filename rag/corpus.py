"""The corpus as the RAG sees it: meeting dates, display titles, cleaning, chunking and the meeting calendar.

Pure functions, no model and no index. build_index.py writes their output to passages.parquet, and
retrieval runs the same calendar functions on that table, so "latest" means the same thing everywhere.

Dates: Fed documents and ECB statements carry the meeting date; ECB accounts carry their publication
date (about 4 weeks later), so their meeting date comes from the title ("Meeting of 28-29 October 2026"
-> 2026-10-29, the last day). A statement and the account of the same meeting share `meeting_date`.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import NamedTuple

from rag import config

MONTH_NAMES = ("January", "February", "March", "April", "May", "June", "July", "August", "September",
               "October", "November", "December")
MONTHS = {name: number for number, name in enumerate(MONTH_NAMES, 1)}
BANK_NAMES = {"fed": "Fed", "ecb": "ECB"}
DOC_TYPE_NAMES = {
    ("fed", "statement"): "FOMC statement",
    ("fed", "minutes"): "FOMC minutes",
    ("ecb", "statement"): "monetary policy statement",
    ("ecb", "account"): "monetary policy account",
}
ACCOUNT_TITLE_RE = re.compile(r"Meeting of .*?(\d{1,2})\s+([A-Z][a-z]+)\s+(\d{4})")


class DocMeta(NamedTuple):
    """What the meeting calendar needs to know about a document."""
    doc_id: str
    bank: str
    doc_type: str
    meeting_date: str
    is_meeting: bool


@dataclass(frozen=True)
class Document:
    doc_id: str
    bank: str                 # "fed" | "ecb"
    doc_type: str             # "statement" | "minutes" | "account"
    date: str                 # as in documents.jsonl (ECB accounts: publication date)
    meeting_date: str         # date of the meeting the document is about
    is_meeting: bool          # False for documents that are not a policy meeting (config.NON_MEETING_DOCS)
    title: str                # display title, built from bank / type / meeting date
    url: str
    paragraphs: tuple[tuple[int, str], ...]

    @property
    def meta(self) -> DocMeta:
        return DocMeta(self.doc_id, self.bank, self.doc_type, self.meeting_date, self.is_meeting)


@dataclass(frozen=True)
class Passage:
    """One indexed unit: a paragraph, or a chunk of a paragraph over MAX_PARAGRAPH_WORDS."""
    passage_id: str           # "<doc_id>_p<n>", or "<doc_id>_p<n>_c<k>" for chunks
    doc_id: str
    bank: str
    doc_type: str
    date: str
    meeting_date: str
    is_meeting: bool
    title: str
    url: str
    paragraph: int
    chunk: int                # 1..n_chunks
    n_chunks: int
    text: str

    @property
    def indexed_text(self) -> str:
        return indexed_text(self.title, self.text)


@dataclass(frozen=True)
class Dropped:
    doc_id: str
    paragraph: int
    rule: str                 # "short" | "duplicate_in_doc" | "boilerplate" | "boilerplate_older_copy"
    text: str


# --------------------------------------------------------------------------- documents

def meeting_date_from_title(title: str) -> str:
    """'Meeting of 15-16 December 2021' -> '2021-12-16' (last day of the meeting)."""
    match = ACCOUNT_TITLE_RE.fullmatch(title.strip())
    if not match or match.group(2) not in MONTHS:
        raise ValueError(f"ECB account title without a meeting date: {title!r}")
    day, month, year = match.groups()
    return date(int(year), MONTHS[month], int(day)).isoformat()


def format_date(iso_date: str) -> str:
    d = date.fromisoformat(iso_date)
    return f"{d.day} {MONTH_NAMES[d.month - 1]} {d.year}"


def display_title(bank: str, doc_type: str, meeting_date: str) -> str:
    """'ECB monetary policy statement, meeting of 29 October 2026'."""
    return f"{BANK_NAMES[bank]} {DOC_TYPE_NAMES[(bank, doc_type)]}, meeting of {format_date(meeting_date)}"


def indexed_text(title: str, text: str) -> str:
    """What is embedded and searched: the passage prefixed with its context."""
    return f"[{title}] {text}"


def to_document(raw: Mapping, non_meeting: Mapping[str, str] = config.NON_MEETING_DOCS) -> Document:
    bank, doc_type = raw["bank"], raw["doc_type"]
    meeting = meeting_date_from_title(raw["title"]) if (bank, doc_type) == ("ecb", "account") else raw["date"]
    title = non_meeting.get(raw["doc_id"]) or display_title(bank, doc_type, meeting)
    paragraphs = tuple((p["n"], p["text"]) for p in raw["paragraphs"])
    return Document(raw["doc_id"], bank, doc_type, raw["date"], meeting, raw["doc_id"] not in non_meeting,
                    title, raw["url"], paragraphs)


def load_documents(path: Path = config.DOCUMENTS_PATH) -> list[Document]:
    with open(path, encoding="utf-8") as f:
        return [to_document(json.loads(line)) for line in f if line.strip()]


def text_hash(text: str) -> str:
    """Short fingerprint of a paragraph, stored next to gold paragraphs to detect renumbering."""
    return hashlib.sha1(" ".join(text.split()).encode("utf-8")).hexdigest()[:12]


# --------------------------------------------------------------------------- cleaning and chunking

def boilerplate_texts(docs: Iterable[Document], share: float = config.BOILERPLATE_SHARE,
                      exempt: frozenset = config.BOILERPLATE_EXEMPT,
                      min_docs: int = config.BOILERPLATE_MIN_DOCS) -> set[tuple[str, str, str]]:
    """(bank, doc_type, text) for paragraph texts found in at least `share` of that bank and type's documents."""
    counts: dict[tuple[str, str], Counter] = defaultdict(Counter)
    n_docs: Counter = Counter()
    for doc in docs:
        n_docs[(doc.bank, doc.doc_type)] += 1
        counts[(doc.bank, doc.doc_type)].update({text for _, text in doc.paragraphs})
    return {(bank, doc_type, text)
            for (bank, doc_type), texts in counts.items() if (bank, doc_type) not in exempt
            for text, n in texts.items() if n >= max(min_docs, share * n_docs[(bank, doc_type)])}


def newest_copies(docs: Iterable[Document], boilerplate: set[tuple[str, str, str]],
                  keep_newest: tuple[str, ...] = config.BOILERPLATE_KEEP_NEWEST) -> dict[tuple[str, str, str], str]:
    """For boilerplate texts with policy content (they start with a `keep_newest` prefix): the doc_id of the copy
    at the latest meeting, which is the one copy kept."""
    newest: dict[tuple[str, str, str], tuple[str, str]] = {}
    for doc in docs:
        for _, text in doc.paragraphs:
            key = (doc.bank, doc.doc_type, text)
            if key in boilerplate and text.startswith(keep_newest):
                newest[key] = max(newest.get(key, ("", "")), (doc.meeting_date, doc.doc_id))
    return {key: doc_id for key, (_, doc_id) in newest.items()}


def clean_paragraphs(docs: list[Document], min_words: int = config.MIN_PARAGRAPH_WORDS
                     ) -> tuple[list[tuple[Document, int, str]], list[Dropped]]:
    """Drop short paragraphs, repeats inside a document and boilerplate; return (kept, dropped).

    Procedural boilerplate loses every copy; boilerplate with policy content keeps its newest copy only.
    """
    boilerplate = boilerplate_texts(docs)
    newest = newest_copies(docs, boilerplate)
    kept: list[tuple[Document, int, str]] = []
    dropped: list[Dropped] = []
    for doc in docs:
        seen: set[str] = set()
        for n, text in doc.paragraphs:
            if len(text.split()) < min_words:
                rule = "short"
            elif text in seen:
                rule = "duplicate_in_doc"
            elif (doc.bank, doc.doc_type, text) in newest:
                rule = None if newest[(doc.bank, doc.doc_type, text)] == doc.doc_id else "boilerplate_older_copy"
            elif (doc.bank, doc.doc_type, text) in boilerplate:
                rule = "boilerplate"
            else:
                rule = None
            seen.add(text)
            if rule:
                dropped.append(Dropped(doc.doc_id, n, rule, text))
            else:
                kept.append((doc, n, text))
    return kept, dropped


def chunk_words(text: str, max_words: int = config.MAX_PARAGRAPH_WORDS, size: int = config.CHUNK_WORDS,
                overlap: int = config.CHUNK_OVERLAP_WORDS) -> list[str]:
    """Split a long paragraph into equal word windows of about `size` words, `overlap` words shared.

    Equal windows avoid a tiny last chunk: 361 words gives 201 + 201 words, not 200 + 200 + 41.
    """
    words = text.split()
    if len(words) <= max_words:
        return [text]
    n_chunks = max(2, round((len(words) - overlap) / (size - overlap)))
    length = -(-(len(words) + (n_chunks - 1) * overlap) // n_chunks)  # ceiling division
    step = length - overlap
    return [" ".join(words[i * step: i * step + length]) for i in range(n_chunks)]


def build_passages(docs: list[Document]) -> tuple[list[Passage], list[Dropped]]:
    kept, dropped = clean_paragraphs(docs)
    passages = []
    for doc, n, text in kept:
        chunks = chunk_words(text)
        for k, chunk in enumerate(chunks, 1):
            passage_id = f"{doc.doc_id}_p{n}" + (f"_c{k}" if len(chunks) > 1 else "")
            passages.append(Passage(passage_id, doc.doc_id, doc.bank, doc.doc_type, doc.date, doc.meeting_date,
                                    doc.is_meeting, doc.title, doc.url, n, k, len(chunks), chunk))
    return passages, dropped


# --------------------------------------------------------------------------- meeting calendar

def meeting_dates(metas: Iterable[DocMeta], bank: str, doc_type: str | None = None) -> list[str]:
    """Sorted meeting dates of a bank (optionally one document type). Non-meeting documents never count."""
    return sorted({m.meeting_date for m in metas
                   if m.is_meeting and m.bank == bank and (doc_type is None or m.doc_type == doc_type)})


def latest_meeting(metas: Iterable[DocMeta], bank: str, doc_type: str | None = None) -> str | None:
    """Latest meeting per bank and document type: the Fed's latest minutes can be older than its latest statement."""
    dates = meeting_dates(metas, bank, doc_type)
    return dates[-1] if dates else None


def previous_meeting(metas: Iterable[DocMeta], bank: str, before: str, doc_type: str | None = None) -> str | None:
    earlier = [d for d in meeting_dates(metas, bank, doc_type) if d < before]
    return earlier[-1] if earlier else None


def meetings_between(metas: Iterable[DocMeta], bank: str, start: str, end: str,
                     doc_type: str | None = None) -> list[str]:
    return [d for d in meeting_dates(metas, bank, doc_type) if start <= d <= end]


def corpus_coverage(metas: Iterable[DocMeta]) -> dict[str, str | None]:
    """Latest meeting date per bank, from the data: {'ecb': '2026-10-29', 'fed': '2026-10-28'}."""
    metas = list(metas)
    return {bank: latest_meeting(metas, bank) for bank in sorted({m.bank for m in metas})}
