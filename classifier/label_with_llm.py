"""Label sentences with the LLM labeller (role "label" in common/llm.py).

    --target corpus   our 2022-2026 sentences (data/sentences_train.csv, test sentences already removed)
                      -> data/llm_labels.csv, the training data of `finetune --source llm/both`
    --target test     the human test set -> classifier/predictions/llm_labeller.csv, which measures how
                      good the training labels are (LLM vs human agreement)

The corpus sample is stratified by bank so the ECB, which publishes longer accounts, does not crowd
out the Fed. Answers are cached in logs/tone_cache.jsonl, so an interrupted run resumes for free.

Usage:
    python -m classifier.label_with_llm --target test
    python -m classifier.label_with_llm --target corpus --n 6000
"""
from __future__ import annotations

import argparse

import pandas as pd

from classifier.baselines import write_predictions
from classifier.data import DATA, load_test
from classifier.labels import normalise
from classifier.llm_tone import ToneLLM

SEED = 42


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", required=True, choices=["corpus", "test"])
    parser.add_argument("--n", type=int, default=6000, help="corpus sentences to label (0 = all)")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    llm = ToneLLM("label", workers=args.workers)
    print(f"labeller: {llm.settings.provider} / {llm.settings.model}")

    if args.target == "test":
        test = load_test()
        labels, _ = llm.label(test["text"].map(normalise).tolist())
        print(f"unparseable answers: {sum(l is None for l in labels)} (counted as neutral)")
        print(write_predictions("llm_labeller", test, [l or "neutral" for l in labels]))
        return

    corpus = pd.read_csv(DATA / "sentences_train.csv")
    if args.n and args.n < len(corpus):
        share = args.n / len(corpus)
        corpus = corpus.groupby("bank", group_keys=False).sample(frac=share, random_state=SEED)
    labels, raw = llm.label(corpus["text"].map(normalise).tolist())
    out = corpus.assign(label=labels, raw_answer=raw, year=corpus["date"].str[:4].astype(int))
    out[["sent_id", "text", "label", "raw_answer", "bank", "doc_type", "date", "year"]].to_csv(
        DATA / "llm_labels.csv", index=False)
    print(out["label"].value_counts(dropna=False).to_string())
    print(f"-> {DATA / 'llm_labels.csv'} ({out['label'].notna().sum()} usable labels)")


if __name__ == "__main__":
    main()
