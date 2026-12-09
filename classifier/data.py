"""Load the labelled data of part C.

    human_train.csv   WCB train + TDW train (human labels), built by scripts/load_human_labels.py
    human_test.csv    WCB val + WCB test + TDW test (human labels): every reported result
    llm_labels.csv    our 2022-2026 corpus sentences labelled by an LLM (classifier/label_with_llm.py)

The validation set is carved out of human_train (stratified by bank and label, fixed seed): the WCB
validation split already went to the test set, so it cannot be used for model selection.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from classifier.labels import LABELS, normalise

DATA = Path(__file__).resolve().parents[1] / "data"
VAL_FRACTION = 0.1
SEED = 42


def load_test(data: Path = DATA) -> pd.DataFrame:
    """Human test set with a stable row id; the id is the join key of every prediction file."""
    test = pd.read_csv(data / "human_test.csv")
    test.insert(0, "id", range(len(test)))
    return _check(test)


def load_train_val(data: Path = DATA, source: str = "human", seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training and validation frames.

    source: "human" (WCB + TDW train), "llm" (our LLM-labelled corpus sentences) or "both".
    Validation always comes from the human training data, whatever the source, so runs are
    selected on the same human labels and stay comparable.
    """
    human = _check(pd.read_csv(data / "human_train.csv"))
    val = (human.groupby(["bank", "label"], group_keys=False)
           .sample(frac=VAL_FRACTION, random_state=SEED))   # fixed: the same val set for every run
    human_rest = human.drop(val.index)

    if source == "human":
        train = human_rest
    elif source in ("llm", "both"):
        llm = load_llm_labels(data)
        train = llm if source == "llm" else pd.concat([human_rest, llm], ignore_index=True)
    else:
        raise ValueError(f"unknown training source: {source}")

    # Never train on a sentence that is in the validation or the test set.
    held_out = set(val["text"].map(normalise)) | set(load_test(data)["text"].map(normalise))
    train = train[~train["text"].map(normalise).isin(held_out)]
    return train.sample(frac=1, random_state=seed).reset_index(drop=True), val.reset_index(drop=True)


def load_llm_labels(data: Path = DATA) -> pd.DataFrame:
    path = data / "llm_labels.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found: run python -m classifier.label_with_llm first")
    llm = pd.read_csv(path)
    llm = llm[llm["label"].isin(LABELS)]   # unparseable LLM answers are kept in the file, not trained on
    return _check(llm.assign(source="llm")[["text", "label", "bank", "source", "year"]])


def _check(df: pd.DataFrame) -> pd.DataFrame:
    bad = set(df["label"]) - set(LABELS)
    if bad:
        raise ValueError(f"unknown labels: {bad}")
    return df
