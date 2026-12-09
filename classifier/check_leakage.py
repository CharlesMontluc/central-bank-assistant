"""Check that no sentence of data/human_test.csv is in any training data (handover, section 4, rule 2).

Sentences are compared after normalisation (lower-cased, punctuation and spaces removed). Checks
data/sentences_train.csv (what the LLM may label), data/llm_labels.csv, data/human_train.csv and the
train split of every variant. Exits with status 1 if any test sentence is found.

Usage:
    python -m classifier.check_leakage
"""
from __future__ import annotations

import sys

import pandas as pd

from classifier.data import DATA, VARIANTS, load_variant, test_overlap


def main() -> int:
    found = 0
    for name in ("sentences_train.csv", "llm_labels.csv", "human_train.csv"):
        path = DATA / name
        if not path.exists():
            print(f"{name}: not found, skipped")
            continue
        n = test_overlap(pd.read_csv(path))
        found += n
        print(f"{name}: {n} test sentences")
    if (DATA / "llm_labels.csv").exists():
        for variant in VARIANTS:
            train, val = load_variant(variant)
            n = test_overlap(train) + test_overlap(val)
            found += n
            print(f"variant {variant} (train + validation): {n} test sentences")
    print("OK: no test sentence in the training data" if found == 0 else f"LEAK: {found} test sentences found")
    return 0 if found == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
