"""Data of part C (handover, sections 3 and 6).

    llm_labels.csv   3,000 corpus sentences labelled by the LLM; split 90 % train / 10 % validation
                     (seed 42, stratified by bank and label)
    human_train.csv  WCB train + TDW train, human labels (variant b)
    human_test.csv   WCB val + test, TDW test: every reported result, evaluated once at the end

Training variants (section 6.3): "llm" (a), "human" (b), "both" (c). The validation set is the same
for the three, the 10 % LLM-labelled split, so the best epoch of every variant is chosen on the same
data and the human test set is never looked at before the end. Sentences equal to, containing or
contained in a human test sentence (near-duplicates) are dropped from training and validation.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from classifier.labels import LABELS, match_key

DATA = Path(__file__).resolve().parents[1] / "data"
SEED = 42
VAL_FRACTION = 0.1
VARIANTS = ("llm", "human", "both")


def load_test(data: Path = DATA) -> pd.DataFrame:
    """Human test set with a stable row id (the row number), the join key of predictions_test.csv."""
    test = pd.read_csv(data / "human_test.csv")
    test.insert(0, "id", range(len(test)))
    return _check(test)


def load_human_train(data: Path = DATA) -> pd.DataFrame:
    return _check(pd.read_csv(data / "human_train.csv"))[["text", "label", "bank"]]


def load_llm_split(data: Path = DATA, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train, validation) of the LLM-labelled sentences: 90 / 10, stratified by bank and label."""
    path = data / "llm_labels.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found: run python -m classifier.llm_label first")
    llm = _check(pd.read_csv(path))
    val = llm.groupby(["bank", "label"], group_keys=False).sample(frac=VAL_FRACTION, random_state=seed)
    return llm.drop(val.index)[["text", "label", "bank"]], val[["text", "label", "bank"]]


def load_variant(variant: str, data: Path = DATA, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train, validation) for a training variant; no test or validation sentence is ever in train."""
    llm_train, val = load_llm_split(data, seed)
    val = val[~near_test_mask(val, data)]
    if variant == "llm":
        train = llm_train
    elif variant == "human":
        train = load_human_train(data)
    elif variant == "both":
        train = pd.concat([llm_train, load_human_train(data)], ignore_index=True)
    else:
        raise ValueError(f"unknown variant {variant!r}, expected one of {VARIANTS}")
    held_out = set(val["text"].map(match_key)) | set(load_test(data)["text"].map(match_key))
    train = train[~train["text"].map(match_key).isin(held_out)]
    train = train[~near_test_mask(train, data)]   # near-duplicates of test sentences, as in load_human_labels.py
    return train.sample(frac=1, random_state=seed).reset_index(drop=True), val.reset_index(drop=True)


def test_overlap(frame: pd.DataFrame, data: Path = DATA) -> int:
    """Number of rows of `frame` whose sentence is in human_test.csv, after normalisation."""
    test_keys = set(load_test(data)["text"].map(match_key))
    return int(frame["text"].map(match_key).isin(test_keys).sum())


NEAR_MIN_WORDS = 6   # same rule as scripts/load_human_labels.py: shorter fragments match almost anything


def near_test_mask(frame: pd.DataFrame, data: Path = DATA) -> pd.Series:
    """True for rows of `frame` that contain, or are contained in, a human test sentence of at least
    6 words (WCB splits sentences on "i.e.", so a test sentence can be a fragment of one of ours)."""
    test_text = load_test(data)["text"]
    long_keys = [match_key(t) for t in test_text if len(str(t).split()) >= NEAR_MIN_WORDS]
    keys = frame["text"].map(match_key)
    return keys.map(lambda k: any(t in k or (len(k) > 30 and k in t) for t in long_keys))


def near_test_overlap(frame: pd.DataFrame, data: Path = DATA) -> int:
    return int(near_test_mask(frame, data).sum())


def _check(df: pd.DataFrame) -> pd.DataFrame:
    bad = set(df["label"].dropna()) - set(LABELS)
    if bad:
        raise ValueError(f"unknown labels: {bad}")
    return df
