"""Tests for rag/corpus.py, rag/lookup.py and the one-command index build.

Unit tests use small synthetic documents; the `real` tests check invariants of data/documents.jsonl that
must survive the 10 Dec refresh (no hard-coded document counts).
"""
from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rag import config, corpus, lookup, vector_index

ROOT = Path(__file__).resolve().parents[1]


def sentence(i: int, topic: str = "inflation") -> str:
    return (f"Paragraph {i}: members noted that {topic} had moved since the previous meeting "
            "and discussed the outlook carefully.")


def raw_doc(doc_id: str, bank: str, doc_type: str, date: str, paragraphs: list[str], title: str = "") -> dict:
    return {"doc_id": doc_id, "bank": bank, "doc_type": doc_type, "date": date, "url": f"https://example.org/{doc_id}",
            "title": title, "paragraphs": [{"n": n, "text": text} for n, text in enumerate(paragraphs, 1)]}


def doc(doc_id: str, bank: str, doc_type: str, date: str, title: str = "", paragraphs: list[str] | None = None):
    return corpus.to_document(raw_doc(doc_id, bank, doc_type, date, paragraphs or [sentence(1)], title))


@pytest.fixture(scope="module")
def real_docs() -> list[corpus.Document]:
    return corpus.load_documents()


# --------------------------------------------------------------------------- meeting dates (a)

@pytest.mark.parametrize("title, expected", [
    ("Meeting of 15-16 December 2021", "2021-12-16"),
    ("Meeting of 28-29 October 2026", "2026-10-29"),
    ("Meeting of 31 January-1 February 2024", "2024-02-01"),
])
def test_meeting_date_is_last_day_of_the_meeting_in_the_title(title, expected):
    assert corpus.meeting_date_from_title(title) == expected


@pytest.mark.parametrize("title", ["Monetary policy statement (with Q&A)", "Meeting of 28-29 Octobre 2026"])
def test_title_without_meeting_date_is_rejected(title):
    with pytest.raises(ValueError):
        corpus.meeting_date_from_title(title)


def test_account_and_statement_of_the_same_meeting_share_meeting_date():
    statement = doc("ecb_statement_20261029", "ecb", "statement", "2026-10-29")
    account = doc("ecb_account_20261126", "ecb", "account", "2026-11-26", title="Meeting of 28-29 October 2026")
    assert account.date == "2026-11-26"  # publication date is kept, but not used for filtering
    assert account.meeting_date == statement.meeting_date == "2026-10-29"
    assert account.title == "ECB monetary policy account, meeting of 29 October 2026"
    assert statement.title == "ECB monetary policy statement, meeting of 29 October 2026"


def test_real_corpus_every_ecb_statement_has_its_account(real_docs):
    statements = {d.meeting_date for d in real_docs if (d.bank, d.doc_type) == ("ecb", "statement")}
    accounts = {d.meeting_date for d in real_docs if (d.bank, d.doc_type) == ("ecb", "account")}
    published_later = {d.meeting_date for d in real_docs if d.doc_type == "account" and d.date > d.meeting_date}
    assert accounts == published_later  # every account is dated by its publication, after the meeting
    # the newest statement's account may not be published yet; older ones all are
    assert statements - accounts <= {max(statements)}
    # the only accounts without a statement are for meetings before the first statement (Dec 2021)
    assert all(day < min(statements) for day in accounts - statements)


# --------------------------------------------------------------------------- non-meeting document (b)

def test_strategy_statement_is_searchable_but_not_a_meeting(real_docs):
    strategy = next(d for d in real_docs if d.doc_id == "fed_statement_20250822")
    assert not strategy.is_meeting
    assert strategy.title.startswith("Fed statement on longer-run goals")
    passages, _ = corpus.build_passages(real_docs)
    kept = [p for p in passages if p.doc_id == "fed_statement_20250822"]
    assert kept and not any(p.is_meeting for p in kept)


def test_non_meeting_document_never_counts_as_latest_previous_or_comparison_point():
    docs = [doc("fed_statement_20250730", "fed", "statement", "2025-07-30"),
            doc("fed_statement_20250822", "fed", "statement", "2025-08-22"),
            doc("fed_statement_20250917", "fed", "statement", "2025-09-17")]
    metas = [d.meta for d in docs[:2]]
    assert corpus.latest_meeting(metas, "fed") == "2025-07-30"
    assert corpus.latest_meeting(metas, "fed", "statement") == "2025-07-30"
    metas = [d.meta for d in docs]
    assert corpus.previous_meeting(metas, "fed", before="2025-09-17") == "2025-07-30"
    assert corpus.meetings_between(metas, "fed", "2025-08-01", "2025-08-31") == []
    assert "2025-08-22" not in corpus.meeting_dates(metas, "fed")


def test_real_corpus_aug_2025_is_not_a_fed_meeting(real_docs):
    metas = [d.meta for d in real_docs]
    assert "2025-08-22" not in corpus.meeting_dates(metas, "fed")
    assert corpus.previous_meeting(metas, "fed", before="2025-09-17") == "2025-07-30"
    assert corpus.meetings_between(metas, "fed", "2025-07-01", "2025-09-30") == ["2025-07-30", "2025-09-17"]


# --------------------------------------------------------------------------- latest per bank and type (c)

def test_latest_is_per_bank_and_document_type():
    docs = [doc("fed_statement_20261028", "fed", "statement", "2026-10-28"),
            doc("fed_minutes_20261028", "fed", "minutes", "2026-10-28"),
            doc("fed_statement_20261209", "fed", "statement", "2026-12-09"),  # minutes come ~3 weeks later
            doc("ecb_statement_20261029", "ecb", "statement", "2026-10-29"),
            doc("ecb_account_20261126", "ecb", "account", "2026-11-26", title="Meeting of 28-29 October 2026")]
    metas = [d.meta for d in docs]
    assert corpus.latest_meeting(metas, "fed") == "2026-12-09"
    assert corpus.latest_meeting(metas, "fed", "statement") == "2026-12-09"
    assert corpus.latest_meeting(metas, "fed", "minutes") == "2026-10-28"
    assert corpus.latest_meeting(metas, "ecb", "account") == "2026-10-29"  # meeting date, not 2026-11-26
    assert corpus.latest_meeting(metas, "ecb") == "2026-10-29"
    assert corpus.latest_meeting(metas, "boe") is None
    assert corpus.previous_meeting(metas, "fed", before=corpus.latest_meeting(metas, "fed")) == "2026-10-28"


def test_corpus_coverage_is_computed_from_the_data():
    docs = [doc("fed_statement_20261028", "fed", "statement", "2026-10-28"),
            doc("ecb_statement_20261029", "ecb", "statement", "2026-10-29")]
    assert corpus.corpus_coverage(d.meta for d in docs) == {"ecb": "2026-10-29", "fed": "2026-10-28"}
    docs.append(doc("fed_statement_20261209", "fed", "statement", "2026-12-09"))
    assert corpus.corpus_coverage(d.meta for d in docs)["fed"] == "2026-12-09"


def test_real_corpus_latest_account_matches_latest_statement(real_docs):
    metas = [d.meta for d in real_docs]
    assert corpus.latest_meeting(metas, "ecb", "account") <= corpus.latest_meeting(metas, "ecb", "statement")
    coverage = corpus.corpus_coverage(metas)
    assert set(coverage) == {"ecb", "fed"}
    assert coverage["fed"] == max(d.meeting_date for d in real_docs if d.bank == "fed" and d.is_meeting)


# --------------------------------------------------------------------------- cleaning and chunking

def test_cleaning_rules():
    boiler = "I will now outline in more detail how we see the economy and inflation developing and then explain."
    greeting = "Good afternoon, the Vice-President and I welcome you."
    statements = [doc(f"ecb_statement_2026010{i}", "ecb", "statement", f"2026-01-0{i}",
                      paragraphs=[boiler, sentence(i), sentence(i), greeting])
                  for i in range(1, 5)]
    fed = [doc(f"fed_statement_2026010{i}", "fed", "statement", f"2026-01-0{i}", paragraphs=[boiler, sentence(i)])
           for i in range(1, 5)]
    kept, dropped = corpus.clean_paragraphs(statements + fed)
    rules = {(d.doc_id, d.paragraph): d.rule for d in dropped}
    assert rules[("ecb_statement_20260101", 1)] == "boilerplate"      # in 4 of 4 ECB statements
    assert rules[("ecb_statement_20260101", 3)] == "duplicate_in_doc"
    assert rules[("ecb_statement_20260101", 4)] == "short"
    assert ("fed_statement_20260101", 1) not in rules                  # Fed statements are exempt
    assert len(kept) == 4 + 8


DOLLAR_ROLL = ("Engage in dollar roll and coupon swap transactions as necessary to facilitate settlement of the "
               "Federal Reserve's agency MBS transactions.")
RATIFIED = ("By unanimous vote, the Committee ratified the Desk's domestic transactions over the intermeeting period. "
            "There were no intervention operations in foreign currencies for the System's account.")


def test_policy_boilerplate_keeps_only_its_newest_copy():
    rare_policy = ("In assessing the appropriate stance of monetary policy, the Committee will monitor "
                   "incoming data closely.")
    minutes = [doc(f"fed_minutes_2026010{i}", "fed", "minutes", f"2026-01-0{i}",
                   paragraphs=[DOLLAR_ROLL, RATIFIED, sentence(i)] + ([rare_policy] if i == 2 else []))
               for i in range(1, 5)]
    kept, dropped = corpus.clean_paragraphs(minutes)
    rules = {(d.doc_id, d.paragraph): d.rule for d in dropped}
    assert [d.doc_id for d, _, text in kept if text == DOLLAR_ROLL] == ["fed_minutes_20260104"]  # newest meeting
    assert [rules[(f"fed_minutes_2026010{i}", 1)] for i in range(1, 4)] == ["boilerplate_older_copy"] * 3
    assert [rules[(f"fed_minutes_2026010{i}", 2)] for i in range(1, 5)] == ["boilerplate"] * 4  # procedural
    assert [d.doc_id for d, _, text in kept if text == rare_policy] == ["fed_minutes_20260102"]  # under threshold


def test_real_corpus_policy_boilerplate_has_exactly_one_copy_at_its_latest_meeting(real_docs):
    passages, dropped = corpus.build_passages(real_docs)
    newest = corpus.newest_copies(real_docs, corpus.boilerplate_texts(real_docs))
    assert len(newest) == len(config.BOILERPLATE_KEEP_NEWEST)  # each listed text is boilerplate today
    for (bank, doc_type, text), doc_id in newest.items():
        copies = [p for p in passages if (p.bank, p.doc_type, p.text) == (bank, doc_type, text)]
        assert [p.doc_id for p in copies] == [doc_id]
        with_text = [d for d in real_docs
                     if (d.bank, d.doc_type) == (bank, doc_type) and text in dict(d.paragraphs).values()]
        assert copies[0].meeting_date == max(d.meeting_date for d in with_text)
    procedural = {d.text for d in dropped if d.rule == "boilerplate"}
    assert not any(p.text in procedural for p in passages)


def test_dollar_roll_query_finds_the_kept_passage(real_docs):
    passages, _ = corpus.build_passages(real_docs)
    table = pd.DataFrame([asdict(p) for p in passages])
    hits = lookup.search(table, ["dollar roll and coupon swap transactions"])
    assert len(hits) == 1
    assert hits.iloc[0]["doc_type"] == "minutes"
    assert hits.iloc[0]["meeting_date"] == max(d.meeting_date for d in real_docs
                                                if any("dollar roll" in text for _, text in d.paragraphs))


@pytest.mark.network
@pytest.mark.integration
def test_dollar_roll_query_finds_the_kept_passage_in_the_built_index():
    from sentence_transformers import SentenceTransformer

    index_path = config.INDEX_DIR / config.INDEX_FILE
    if not index_path.exists():
        pytest.skip("run `python -m rag.build_index` first")
    table = pd.read_parquet(config.INDEX_DIR / config.PASSAGES_FILE)
    kept = table.index[table["text"].str.contains("dollar roll", case=False)].tolist()
    assert len(kept) == 1
    model = SentenceTransformer(config.EMBED_MODEL, device="cpu")
    query = model.encode(["dollar roll and coupon swap transactions"], normalize_embeddings=True)[0]
    scores = vector_index.read_vectors(index_path) @ query
    assert kept[0] in np.argsort(-scores)[:5]


@pytest.mark.parametrize("n_words, n_chunks", [(250, 1), (251, 2), (361, 2), (655, 4)])
def test_long_paragraphs_are_cut_into_overlapping_chunks(n_words, n_chunks):
    words = [f"w{i}" for i in range(n_words)]
    chunks = [c.split() for c in corpus.chunk_words(" ".join(words))]
    assert len(chunks) == n_chunks
    assert chunks[0][0] == "w0" and chunks[-1][-1] == f"w{n_words - 1}"
    for previous, current in zip(chunks, chunks[1:]):
        assert previous[-config.CHUNK_OVERLAP_WORDS:] == current[:config.CHUNK_OVERLAP_WORDS]
        assert len(current) <= 250


def test_real_corpus_passages(real_docs):
    passages, dropped = corpus.build_passages(real_docs)
    assert len({p.passage_id for p in passages}) == len(passages)
    assert all(len(p.text.split()) >= config.MIN_PARAGRAPH_WORDS for p in passages)
    assert all(len(p.text.split()) <= config.MAX_PARAGRAPH_WORDS for p in passages)
    assert {d.rule for d in dropped} <= {"short", "duplicate_in_doc", "boilerplate", "boilerplate_older_copy"}
    for doc_ in real_docs:  # no repeated paragraph left inside a document
        texts = [p.text for p in passages if p.doc_id == doc_.doc_id and p.n_chunks == 1]
        assert len(texts) == len(set(texts))
    statement = next(p for p in passages if p.doc_id == "ecb_statement_20261029")
    assert statement.indexed_text.startswith("[ECB monetary policy statement, meeting of 29 October 2026] ")


# --------------------------------------------------------------------------- lookup

def test_lookup_finds_passages_containing_every_term(real_docs):
    passages, _ = corpus.build_passages(real_docs)
    table = pd.DataFrame([asdict(p) for p in passages])
    hits = lookup.search(table, ["omicron", "variant"], limit=100)
    assert len(hits) > 0
    assert hits["text"].str.lower().str.contains("omicron").all()
    assert hits["meeting_date"].is_monotonic_decreasing
    fed_2022 = lookup.search(table, ["omicron"], bank="fed", year=2022, limit=100)
    assert len(fed_2022) > 0 and set(fed_2022["bank"]) == {"fed"}
    assert fed_2022["meeting_date"].str.startswith("2022").all()


# --------------------------------------------------------------------------- one-command build (d)

@pytest.mark.network
@pytest.mark.integration
def test_index_rebuilds_with_one_command(tmp_path):
    keep = {"ecb_statement_20261029", "ecb_account_20261126", "fed_statement_20250822"}
    lines = [line for line in config.DOCUMENTS_PATH.read_text(encoding="utf-8").splitlines()
             if json.loads(line)["doc_id"] in keep]
    data = tmp_path / "documents.jsonl"
    data.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = tmp_path / "index"

    result = subprocess.run([sys.executable, "-m", "rag.build_index", "--data", str(data), "--out", str(out)],
                            cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr[-2000:]

    passages = pd.read_parquet(out / config.PASSAGES_FILE)
    vectors = vector_index.read_vectors(out / config.INDEX_FILE)
    report = json.loads((out / config.BUILD_REPORT_FILE).read_text(encoding="utf-8"))
    assert len(vectors) == len(passages) == report["n_passages"] > 0
    assert report["n_documents"] == 3
    assert report["corpus_coverage"] == {"ecb": "2026-10-29", "fed": None}  # the Fed doc is not a meeting
    assert set(passages["doc_id"]) == keep
    # row i of the index is row i of the table: each stored vector finds itself first, at cosine ~1
    scores = vectors[:5] @ vectors.T
    assert list(scores.argmax(axis=1)) == [0, 1, 2, 3, 4]
    assert scores.max(axis=1) == pytest.approx(1.0, abs=1e-4)
