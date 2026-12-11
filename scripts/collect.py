"""Download and clean central bank documents for the RAG corpus and the tone classifier.

Core banks (for now): Fed (FOMC statements and minutes) and ECB (monetary policy
statements and accounts).

Outputs, in --out (default: data/):
    raw/<bank>/<doc_id>.html   cached downloads (ignored by git)
    documents.jsonl            one line per document, with numbered paragraphs
    sentences.csv              one line per sentence (input for labelling)

Usage:
    python scripts/collect.py                       # Fed + ECB, 2022-2026
    python scripts/collect.py --banks ecb --start 2024 --end 2025
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import requests
from bs4 import BeautifulSoup

USER_AGENT = "central-bank-assistant student project (AIDAMS course)"
SLEEP_SECONDS = 1.0  # be polite: one request per second

FED_CALENDAR = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
FED_BASE = "https://www.federalreserve.gov"
ECB_BASE = "https://www.ecb.europa.eu"
ECB_LISTS = {
    "statement": ECB_BASE + "/press/press_conference/monetary-policy-statement/{year}/html/index_include.en.html",
    "account": ECB_BASE + "/press/accounts/{year}/html/index_include.en.html",
}

MIN_PARAGRAPH_CHARS = 40
MIN_SENTENCE_WORDS = 6


@dataclass
class Document:
    doc_id: str
    bank: str
    doc_type: str
    date: str  # YYYY-MM-DD (Fed: meeting/decision date; ECB: publication date)
    url: str
    title: str = ""
    paragraphs: list[dict] = field(default_factory=list)


# --------------------------------------------------------------------------- download

session = requests.Session()
session.headers["User-Agent"] = USER_AGENT


RETRIES = 3          # attempts per page for transient errors (timeouts, 429, 5xx)
RETRY_WAIT_SECONDS = 5


def fetch(url: str, cache: Path | None = None) -> str:
    """Download a page (or read it from the cache), retrying transient errors."""
    if cache is not None and cache.exists():
        return cache.read_text(encoding="utf-8")
    for attempt in range(1, RETRIES + 1):
        time.sleep(SLEEP_SECONDS if attempt == 1 else RETRY_WAIT_SECONDS * attempt)
        try:
            response = session.get(url, timeout=30)
            transient = response.status_code == 429 or response.status_code >= 500
            if transient and attempt < RETRIES:
                print(f"  HTTP {response.status_code} on {url}, retrying ({attempt}/{RETRIES})")
                continue
            response.raise_for_status()
            break
        except (requests.ConnectionError, requests.Timeout) as error:
            if attempt == RETRIES:
                raise
            print(f"  {type(error).__name__} on {url}, retrying ({attempt}/{RETRIES})")
    # The Fed sends "Content-Type: text/html" without a charset, so requests falls back to Latin-1
    # while the pages are UTF-8 ("—" came out as "â€”"). Use the detected encoding in that case.
    if "charset" not in response.headers.get("content-type", "").lower():
        response.encoding = response.apparent_encoding
    html = response.text
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(html, encoding="utf-8")
    return html


def iso(yyyymmdd: str) -> str:
    return f"{yyyymmdd[:4]}-{yyyymmdd[4:6]}-{yyyymmdd[6:8]}"


# --------------------------------------------------------------------------- list documents

def list_fed(start: int, end: int) -> list[Document]:
    html = fetch(FED_CALENDAR)
    docs: dict[str, Document] = {}
    patterns = {
        "statement": r"/newsevents/pressreleases/monetary(\d{8})a\.htm",
        "minutes": r"/monetarypolicy/fomcminutes(\d{8})\.htm",
    }
    for doc_type, pattern in patterns.items():
        found = 0
        for match in re.finditer(pattern, html):
            date = match.group(1)
            if start <= int(date[:4]) <= end:
                doc_id = f"fed_{doc_type}_{date}"
                docs[doc_id] = Document(doc_id, "fed", doc_type, iso(date), FED_BASE + match.group(0))
                found += 1
        if not found:  # same rule as the ECB lists: an empty listing stops the script
            raise SystemExit(f"Fed {doc_type}: no document found for {start}-{end} at {FED_CALENDAR}")
    return sorted(docs.values(), key=lambda d: d.doc_id)


def list_ecb(start: int, end: int) -> list[Document]:
    docs: dict[str, Document] = {}
    prefixes = {"statement": "is", "account": "mg"}
    for doc_type, list_url in ECB_LISTS.items():
        prefix = prefixes[doc_type]
        for year in range(start, end + 1):
            # A failed listing used to be skipped, which silently dropped a whole year of ECB
            # documents. fetch() already retries transient errors; anything left is fatal.
            html = fetch(list_url.format(year=year))
            pattern = rf"/press/[\w\-/]+/{year}/html/ecb\.{prefix}(\d{{6}})~\w+\.en\.html"
            matches = list(re.finditer(pattern, html))
            if not matches:
                raise SystemExit(f"ECB {doc_type} list {year}: no document found at {list_url.format(year=year)}")
            for match in matches:
                date = "20" + match.group(1)
                doc_id = f"ecb_{doc_type}_{date}"
                docs[doc_id] = Document(doc_id, "ecb", doc_type, iso(date), ECB_BASE + match.group(0))
    return sorted(docs.values(), key=lambda d: d.doc_id)


# --------------------------------------------------------------------------- parse

def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


# Paragraphs that are lists of people or page furniture, not policy text.
BOILERPLATE_PREFIXES = (
    "Present:", "PRESENT:", "Attendance", "Others present", "Others Present", "Alternate Members",
    "Members of the Governing Council", "Other members of the Executive Board",
    "Representatives of the Commission", "Release Date", "Last Update", "Reproduction is permitted",
    "Media contacts", "Contact:", "Back to Top",
)


def is_boilerplate(text: str) -> bool:
    """True for attendance lists and similar paragraphs that should not enter the corpus."""
    if text.startswith(BOILERPLATE_PREFIXES):
        return True
    # Attendance entries ("Lorie K. Logan, Manager, System Open Market Account", "Mr Lane, ...")
    # and section labels never end like a sentence; policy text always does.
    if not re.search(r"[.?!][\"”')\]]*$", text):
        return True
    # Footnotes ("2. Attended Tuesday's session only."), starred notes, signature lines,
    # the opening greeting of ECB press conferences and the hand-over to the Q&A.
    if re.match(r"^\d+\.\s", text) or text.startswith("*") or "____" in text:
        return True
    if text.startswith(("Notation Vote", "Release of the next", "Good afternoon")):
        return True
    if "ready to take your questions" in text.lower():
        return True
    # Lists of names: many separators and almost no verbs in a long paragraph,
    # e.g. "Jerome H. Powell, Chair; John C. Williams, Vice Chair; Michael S. Barr; ...".
    separators = text.count(";") + text.count(" and ")
    if separators >= 6 and len(re.findall(r"\b[A-Z]\. ", text)) >= 4:
        return True
    return False


def extract_paragraphs(html: str, bank: str, doc_type: str) -> tuple[str, list[str]]:
    """Return (title, paragraphs) from a document page."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
        tag.decompose()

    title = clean(soup.title.get_text()) if soup.title else ""
    if bank == "fed":
        root = soup.select_one("#article") or soup.select_one("#content") or soup.body
    else:
        # ECB pages have several "section" blocks; the text is in the one with the most paragraphs
        # (taking the first one gave an empty document for some accounts).
        sections = soup.select("main .section")
        root = (max(sections, key=lambda s: len(s.find_all("p"))) if sections else None) \
            or soup.select_one("main") or soup.body
    if root is None:
        return title, []

    paragraphs: list[str] = []
    for p in root.find_all(["p", "li"]):
        if p.find_parent("li") is not None and p.name == "p":
            continue  # avoid counting the same text twice
        text = clean(p.get_text(" "))
        if len(text) < MIN_PARAGRAPH_CHARS:
            continue
        if bank == "fed" and text.startswith(("For media inquiries", "Implementation Note", "Voting for", "Voting against")):
            continue
        # ECB statements: keep the statement, stop before the journalists' Q&A.
        if bank == "ecb" and doc_type == "statement" and "ready to take your questions" in text.lower():
            break
        if is_boilerplate(text):
            continue
        paragraphs.append(text)
    return title, paragraphs


def split_sentences(text: str) -> list[str]:
    try:
        import pysbd

        segmenter = split_sentences.__dict__.setdefault("seg", pysbd.Segmenter(language="en", clean=False))
        sentences = segmenter.segment(text)
    except ImportError:  # simple fallback
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
    return [clean(s) for s in sentences if len(s.split()) >= MIN_SENTENCE_WORDS]


# --------------------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--banks", nargs="+", default=["fed", "ecb"], choices=["fed", "ecb"])
    parser.add_argument("--start", type=int, default=2022)
    parser.add_argument("--end", type=int, default=2026)
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()

    listers = {"fed": list_fed, "ecb": list_ecb}
    docs: list[Document] = []
    for bank in args.banks:
        found = listers[bank](args.start, args.end)
        print(f"{bank}: {len(found)} documents found")
        docs += found

    kept: list[Document] = []
    failed: list[str] = []
    for i, doc in enumerate(docs, 1):
        cache = args.out / "raw" / doc.bank / f"{doc.doc_id}.html"
        try:
            html = fetch(doc.url, cache)
        except requests.RequestException as error:
            print(f"  [{i}/{len(docs)}] FAILED {doc.doc_id}: {error}")
            failed.append(doc.doc_id)
            continue
        doc.title, paragraphs = extract_paragraphs(html, doc.bank, doc.doc_type)
        doc.paragraphs = [{"n": n, "text": text} for n, text in enumerate(paragraphs, 1)]
        if not doc.paragraphs:
            print(f"  [{i}/{len(docs)}] EMPTY {doc.doc_id} (check the parser)")
            failed.append(doc.doc_id)
            continue
        kept.append(doc)
        print(f"  [{i}/{len(docs)}] {doc.doc_id}: {len(doc.paragraphs)} paragraphs")

    # A failed or empty document would silently disappear from the corpus: stop before overwriting
    # the previous files. Downloaded pages are cached, so a re-run only fetches what is missing.
    if failed:
        raise SystemExit(f"{len(failed)} document(s) failed or came out empty: {', '.join(failed)}. "
                         "Nothing was written; run the script again.")

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "documents.jsonl", "w", encoding="utf-8") as f:
        for doc in kept:
            f.write(json.dumps(doc.__dict__, ensure_ascii=False) + "\n")

    n_sentences = 0
    with open(args.out / "sentences.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sent_id", "doc_id", "bank", "doc_type", "date", "paragraph", "text"])
        for doc in kept:
            for para in doc.paragraphs:
                for k, sentence in enumerate(split_sentences(para["text"]), 1):
                    writer.writerow([f"{doc.doc_id}_p{para['n']}_s{k}", doc.doc_id, doc.bank,
                                     doc.doc_type, doc.date, para["n"], sentence])
                    n_sentences += 1

    print(f"done: {len(kept)} documents, {n_sentences} sentences -> {args.out}")


if __name__ == "__main__":
    main()
