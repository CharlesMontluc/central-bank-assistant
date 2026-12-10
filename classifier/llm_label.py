"""Label sentences with an LLM through common/llm.py (handover, section 6.2).

Corpus labelling (role "label"):
    3,000 sentences of data/sentences_train.csv (the only file the LLM may label), seed 42, at least
    8 words, about 50/50 Fed / ECB and stratified by document type within each bank. 20 sentences
    per call, JSON answer, validated, one retry. Every batch is appended to data/llm_labels.csv as
    soon as it is answered (sent_id, text, bank, label, provider, model), so the script resumes
    where it stopped. That file is committed: the numbers are reproducible without calling the API.

The same prompt and batching serve the two LLM baselines on the human test set (classifier/baselines.py):
the labeller itself (role "label") and the zero-shot baseline (role "baseline", another provider).

Temperature: common/llm.py sends temperature 0 to Groq and Gemini; the Anthropic model rejects the
parameter, so those calls run without it. Reproducibility comes from the saved labels.

Usage:
    python -m classifier.llm_label              # label (or finish labelling) the 3,000 sentences
    python -m classifier.llm_label --n 300      # smaller sample, e.g. to try the prompt first
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import time
from pathlib import Path

import pandas as pd

from classifier.labels import LABELS

DATA = Path(__file__).resolve().parents[1] / "data"
LLM_LABELS = DATA / "llm_labels.csv"
COLUMNS = ["sent_id", "text", "bank", "label", "provider", "model"]
SEED = 42
N_SENTENCES = 3000
MIN_WORDS = 8
BATCH_SIZE = 20
MAX_TOKENS_PER_SENTENCE = 40
MAX_TOKENS_EXTRA = 2000   # room for reasoning models (e.g. gpt-oss), which think before the JSON
CALL_TIMEOUT_S = 120   # a batch of 20 takes longer than the 15 s default of common/llm.py
RATE_LIMIT_WAIT_S = 30
MAX_RATE_LIMIT_WAITS = 6
MAX_FAILED_BATCHES = 3   # stop early on a wrong key or provider instead of looping on errors

SYSTEM = ("You are an expert annotator of central bank communication. You label the monetary policy "
          "stance of sentences from the Federal Reserve and the European Central Bank. "
          "You answer with JSON only.")

GUIDE = """Label each sentence as hawkish, dovish or neutral.

- hawkish: points towards tighter monetary policy (higher rates, a smaller balance sheet): inflation
  too high or rising, an overheating economy, a need to tighten.
- dovish: points towards looser monetary policy (lower rates, more support): inflation falling,
  weak growth, rising unemployment, a need to ease.
- neutral: a statement of fact with no monetary policy signal, a mixed sentence, or a sentence
  unrelated to monetary policy.

Rules adapted from the annotation guide of Shah, Paturi and Chava (ACL 2023):
- Economic status: inflation falling, unemployment rising or low projected growth is dovish; inflation
  rising, unemployment falling, high projected growth, output above potential or shrinking slack is
  hawkish; unemployment or growth described as unchanged or sustained is neutral.
- Energy and house prices: decreasing is dovish, increasing is hawkish.
- Currency: an appreciating domestic currency is dovish, a depreciating one is hawkish.
- Central bank expectations and actions: expecting low inflation or disinflation, falling bond yields
  or narrowing spreads is dovish; expecting high inflation, rising yields or widening spreads is hawkish.
- Wording: an "accommodative" stance is dovish; words such as "mixed", "moderate" or "reaffirmed"
  usually mean neutral.
- A sentence about another country's economy or policy is neutral.
Judge each sentence on its own, as written, without outside knowledge of what happened later."""


def build_prompt(batch: list[tuple[str, str]]) -> str:
    """batch: (id, sentence) pairs. The answer must be a JSON list with one object per id."""
    items = json.dumps([{"id": i, "sentence": s} for i, s in batch], ensure_ascii=False, indent=0)
    return (f"{GUIDE}\n\nSentences:\n{items}\n\n"
            'Answer with a JSON list only, one object per sentence, in the same order: '
            '[{"id": "...", "label": "hawkish" | "dovish" | "neutral"}]')


def parse_answer(raw: str, ids: list[str]) -> dict[str, str]:
    """Validate the JSON answer: every id exactly once, every label known. Raises ValueError."""
    text = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end < start:
        raise ValueError("no JSON list in the answer")
    items = json.loads(text[start:end + 1])
    labels = {}
    for item in items:
        sid, label = str(item.get("id")), str(item.get("label", "")).strip().lower()
        if label not in LABELS:
            raise ValueError(f"unknown label {label!r} for id {sid}")
        labels[sid] = label
    if sorted(labels) != sorted(ids):
        raise ValueError(f"ids do not match: expected {len(ids)}, got {len(labels)}")
    return labels


def label_batch(batch: list[tuple[str, str]], role: str) -> dict[str, str]:
    """Labels for one batch, retried once on an API or format error; {} if it still fails.

    The model sees short ids (1..20), mapped back to the real keys afterwards: long ids are easy
    for a model to copy wrongly. A rate-limit error (429) waits RATE_LIMIT_WAIT_S seconds and does
    not use up an attempt (at most MAX_RATE_LIMIT_WAITS times per batch).
    """
    from common.llm import LLMError, complete
    local = [(str(n), text) for n, (_, text) in enumerate(batch, 1)]
    to_key = {str(n): key for n, (key, _) in enumerate(batch, 1)}
    attempt, waits = 1, 0
    while attempt <= 2:
        try:
            labels = parse_answer(complete(build_prompt(local), role=role, system=SYSTEM,
                                           max_tokens=MAX_TOKENS_PER_SENTENCE * len(batch) + MAX_TOKENS_EXTRA,
                                           timeout=CALL_TIMEOUT_S),
                                  list(to_key))
            return {to_key[n]: label for n, label in labels.items()}
        except (LLMError, ValueError, json.JSONDecodeError) as error:
            if "429" in str(error) and waits < MAX_RATE_LIMIT_WAITS:
                waits += 1
                print(f"  batch {batch[0][0][:40]}..: rate limit, waiting {RATE_LIMIT_WAIT_S} s")
                time.sleep(RATE_LIMIT_WAIT_S)
                continue
            print(f"  batch {batch[0][0][:40]}..: attempt {attempt} failed ({str(error)[:120]})")
            attempt += 1
    return {}


def label_rows(rows: pd.DataFrame, role: str, cache: Path, key: str, extra: list[str]) -> pd.DataFrame:
    """Label rows[key, "text"] with one role, appending each answered batch to `cache` at once.

    Rows already in the cache are skipped, so an interrupted run resumes. Returns the cache content.
    """
    from dotenv import load_dotenv

    from common.llm import role_settings
    load_dotenv()
    settings = role_settings(role, __import__("os").environ)
    done = set(pd.read_csv(cache, dtype={key: str})[key]) if cache.exists() else set()
    todo = rows[~rows[key].astype(str).isin(done)]
    print(f"{role}: {settings.provider} / {settings.model}; {len(done)} cached, {len(todo)} to label")

    columns = [key, "text", *extra, "label", "provider", "model"]
    new_file = not cache.exists()
    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        if new_file:
            writer.writeheader()
        records = todo.to_dict("records")
        failed_in_a_row = 0
        for start in range(0, len(records), BATCH_SIZE):
            chunk = records[start:start + BATCH_SIZE]
            labels = label_batch([(str(r[key]), r["text"]) for r in chunk], role)
            failed_in_a_row = 0 if labels else failed_in_a_row + 1
            if failed_in_a_row == MAX_FAILED_BATCHES:
                raise SystemExit(f"{MAX_FAILED_BATCHES} batches failed in a row: check the {role} provider and "
                                 f"its API key in .env ({settings.provider}). Answers so far are saved; rerun to resume.")
            for r in chunk:
                if str(r[key]) in labels:
                    writer.writerow({key: r[key], "text": r["text"], **{c: r[c] for c in extra},
                                     "label": labels[str(r[key])], "provider": settings.provider,
                                     "model": settings.model})
            f.flush()
            print(f"  {min(start + BATCH_SIZE, len(records))}/{len(records)}")
    return pd.read_csv(cache, dtype={key: str})


def sample_corpus(n: int = N_SENTENCES, seed: int = SEED, data: Path = DATA) -> pd.DataFrame:
    """n sentences of sentences_train.csv: >= MIN_WORDS words, half Fed and half ECB, each bank
    stratified by document type in proportion to its sentences."""
    corpus = pd.read_csv(data / "sentences_train.csv")
    corpus = corpus[corpus["text"].str.split().str.len() >= MIN_WORDS]
    parts = []
    for bank, group in corpus.groupby("bank"):
        share = min(1.0, (n / 2) / len(group))
        parts.append(group.groupby("doc_type", group_keys=False).sample(frac=share, random_state=seed))
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=N_SENTENCES)
    args = parser.parse_args()
    sample = sample_corpus(args.n)
    print(f"sample: {len(sample)} sentences, " + ", ".join(
        f"{b} {c}" for b, c in sample.groupby(["bank", "doc_type"]).size().items()))
    labelled = label_rows(sample, "label", LLM_LABELS, key="sent_id", extra=["bank"])
    print(labelled["label"].value_counts().to_string())
    print(f"-> {LLM_LABELS} ({len(labelled)} labelled sentences)")


if __name__ == "__main__":
    main()
