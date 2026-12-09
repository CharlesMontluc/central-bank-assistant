"""Build the human-labelled train and test sets, and keep every test sentence out of training.

Two public datasets labelled by humans (hawkish / dovish / neutral):

  WCB  World Central Banks, Shah et al. (2025), CC BY-NC-SA 4.0
       https://huggingface.co/collections/gtfintechlab/wcb-678965e38178c63158b45fdf
       Fed and ECB, 1,000 dual-annotated sentences each, split 700 train / 150 val / 150 test
       (config "5768"). Labels hawkish, dovish, neutral, irrelevant; irrelevant -> neutral.
  TDW  Trillion Dollar Words, Shah et al. (ACL 2023), CC BY-NC 4.0
       https://github.com/gtfintechlab/fomc-hawkish-dovish
       Fed only (minutes, speeches, press conferences, 1996-2022): 1,903 train / 476 test
       sentences (seed 5768). Labels 0 dovish, 1 hawkish, 2 neutral.

Test set = WCB val + WCB test + TDW test. The WCB val split goes to the test set because model
choices are made on a held-out slice of our own LLM-labelled sentences instead, which doubles the
ECB test set (300 sentences). Test sentences that also appear in TDW train are dropped: FOMC-RoBERTa
was trained on TDW train, and keeping them would flatter it.

Outputs, in data/:
    human_test.csv       text, label, bank, source, year         (all results are reported here)
    human_train.csv      text, label, bank, source, year         (WCB train + TDW train, no test sentence)
    sentences_train.csv  our corpus sentences minus every human test sentence, near-duplicates included
                         (to be labelled by the LLM)

Usage:
    python scripts/load_human_labels.py                          # downloads WCB and TDW
    python scripts/load_human_labels.py --wcb-jsonl wcb.jsonl --tdw-dir path/to/fomc-hawkish-dovish
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

WCB_DATASETS = {"ecb": "european_central_bank", "fed": "federal_reserve_system"}
WCB_PARQUET = "https://huggingface.co/api/datasets/gtfintechlab/{ds}/parquet/5768/{split}/0.parquet"
WCB_LABELS = {"hawkish": "hawkish", "dovish": "dovish", "neutral": "neutral", "irrelevant": "neutral"}

TDW_BASE = "https://raw.githubusercontent.com/gtfintechlab/fomc-hawkish-dovish/main/training_data/test-and-training"
TDW_FILES = {"train": "training_data/lab-manual-combine-train-5768.xlsx",
             "test": "test_data/lab-manual-combine-test-5768.xlsx"}
TDW_LABELS = {0: "dovish", 1: "hawkish", 2: "neutral"}

COLUMNS = ["text", "label", "bank", "source", "year"]


def normalise(text: str) -> str:
    """Compare sentences ignoring case, punctuation and spacing (WCB text is lower-cased)."""
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", str(text).lower())).strip()


def load_wcb(jsonl: Path | None) -> pd.DataFrame:
    if jsonl:
        raw = pd.read_json(jsonl, lines=True)
    else:
        raw = pd.concat([pd.read_parquet(WCB_PARQUET.format(ds=ds, split=split)).assign(bank=bank, split=split)
                         for bank, ds in WCB_DATASETS.items() for split in ("train", "val", "test")],
                        ignore_index=True)
    out = pd.DataFrame({"text": raw["sentences"], "label": raw["stance_label"].str.lower().map(WCB_LABELS),
                        "bank": raw["bank"], "source": "wcb_" + raw["split"], "year": raw["year"]})
    if out["label"].isna().any():
        raise SystemExit("WCB: unknown stance labels")
    return out


def load_tdw(tdw_dir: Path | None) -> pd.DataFrame:
    frames = []
    for split, rel in TDW_FILES.items():
        path = (tdw_dir / "training_data" / "test-and-training" / rel) if tdw_dir else f"{TDW_BASE}/{rel}"
        raw = pd.read_excel(path)
        frames.append(pd.DataFrame({"text": raw["sentence"], "label": raw["label"].map(TDW_LABELS),
                                    "bank": "fed", "source": f"tdw_{split}", "year": raw["year"]}))
    out = pd.concat(frames, ignore_index=True)
    if out["label"].isna().any():
        raise SystemExit("TDW: unknown labels")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--wcb-jsonl", type=Path, help="local copy of the WCB rows instead of downloading")
    parser.add_argument("--tdw-dir", type=Path, help="local clone of gtfintechlab/fomc-hawkish-dovish")
    args = parser.parse_args()

    labels = pd.concat([load_wcb(args.wcb_jsonl), load_tdw(args.tdw_dir)], ignore_index=True)
    labels["key"] = labels["text"].map(normalise)

    is_test = labels["source"].isin(["wcb_val", "wcb_test", "tdw_test"])
    tdw_train_keys = set(labels.loc[labels["source"] == "tdw_train", "key"])
    seen_by_fomc_roberta = is_test & labels["key"].isin(tdw_train_keys)
    test = labels[is_test & ~seen_by_fomc_roberta].drop_duplicates("key")
    test_keys = set(test["key"])
    train = labels[~is_test & ~labels["key"].isin(test_keys)].drop_duplicates("key")

    test[COLUMNS].to_csv(args.data / "human_test.csv", index=False)
    train[COLUMNS].to_csv(args.data / "human_train.csv", index=False)

    print(f"dropped {seen_by_fomc_roberta.sum()} test sentences that are in TDW train (seen by FOMC-RoBERTa)")
    print(f"\nhuman test set: {len(test)} sentences")
    print(test.groupby(["bank", "source"])["label"].value_counts().unstack(fill_value=0))
    recent = test[test["year"] >= 2022].groupby("bank").size().to_dict()
    print(f"test sentences from 2022 onwards: {recent}")
    print(f"\nhuman train set: {len(train)} sentences "
          f"({', '.join(f'{k}: {v}' for k, v in train['source'].value_counts().items())})")

    sentences = pd.read_csv(args.data / "sentences.csv")
    keys = sentences["text"].map(normalise)
    # WCB splits sentences on "i.e." and similar, so a test sentence can be a fragment of one of our
    # sentences (or the reverse): drop containment matches too, not only exact ones. Short fragments
    # (under 6 words) are skipped, they would match almost anything.
    long_test_keys = [k for k in test_keys if len(k.split()) >= 6]
    near = keys.map(lambda k: any(t in k or k in t for t in long_test_keys))
    leaked = keys.isin(test_keys) | near
    sentences[~leaked].to_csv(args.data / "sentences_train.csv", index=False)
    print(f"\nremoved {leaked.sum()} of our corpus sentences that are, contain or are contained in a human "
          f"test sentence ({(near & ~keys.isin(test_keys)).sum()} near-duplicates); "
          f"{(~leaked).sum()} left in {args.data / 'sentences_train.csv'}")


if __name__ == "__main__":
    main()
