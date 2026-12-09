"""Check that no sentence of data/human_test.csv is in any training data (handover, section 4, rule 2).

Sentences are compared after normalisation (lower-cased, punctuation and spaces removed), exactly
and by containment (near-duplicates, as in scripts/load_human_labels.py). Checks
data/sentences_train.csv (what the LLM may label), data/llm_labels.csv, data/human_train.csv and the
train split of every variant. Exits with status 1 if any test sentence is found.

Usage:
    python -m classifier.check_leakage
"""
from __future__ import annotations

import sys

import pandas as pd

from classifier.data import DATA, VARIANTS, load_variant, near_test_overlap, test_overlap


def main() -> int:
    found = 0
    for name in ("sentences_train.csv", "llm_labels.csv", "human_train.csv"):
        path = DATA / name
        if not path.exists():
            print(f"{name}: not found, skipped")
            continue
        frame = pd.read_csv(path)
        n = test_overlap(frame)
        found += n
        near = near_test_overlap(frame) - n
        note = " (dropped when the variants are loaded)" if near and name != "sentences_train.csv" else ""
        found += near if name == "sentences_train.csv" else 0
        print(f"{name}: {n} test sentences, {near} near-duplicates{note}")
    if (DATA / "llm_labels.csv").exists():
        for variant in VARIANTS:
            train, val = load_variant(variant)
            n = near_test_overlap(train) + near_test_overlap(val)
            found += n
            print(f"variant {variant} (train + validation): {n} test sentences or near-duplicates")
    print("OK: no test sentence in the training data" if found == 0 else f"LEAK: {found} test sentences found")
    return 0 if found == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
