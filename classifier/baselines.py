"""The four baselines of part C (handover, section 6.4), predicted on the human test set.

    base_probe     the base model the brief asks for: frozen roberta-base, mean sentence embedding,
                   logistic regression trained on the same data as variant (a) (LLM labels)   GPU advised
    zero_shot      the simple prompt the brief asks for: the LLM of LLM_BASELINE_PROVIDER, which is
                   not the one that labelled the training data                                   API
    fomc_roberta   gtfintechlab/FOMC-RoBERTa off the shelf (trained on Fed text only)           GPU advised
    llm_labeller   the labelling LLM itself: the LLM / human agreement promised in the proposal  API

Every prediction goes into one column of classifier/predictions_test.csv (id + one column per model),
so the tables can be rebuilt without rerunning anything. The LLM answers are also cached in
classifier/llm_test_cache_<role>.csv, committed with the predictions.

Usage:
    python -m classifier.baselines --check-fomc-mapping      # 5 obvious sentences, before anything else
    python -m classifier.baselines --system fomc_roberta base_probe
    python -m classifier.baselines --system zero_shot llm_labeller   # needs .env
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from classifier.data import load_llm_split, load_test
from classifier.labels import ID2LABEL, match_key, normalise

HERE = Path(__file__).resolve().parent
PREDICTIONS = HERE / "predictions_test.csv"
FOMC_ROBERTA = "gtfintechlab/FOMC-RoBERTa"
BASE_MODEL = "roberta-base"
MAX_LENGTH = 128
SEED = 42

# Sentences whose tone is obvious, to check FOMC-RoBERTa's output mapping before using it.
OBVIOUS = [
    ("the committee decided to raise the target range for the federal funds rate, as inflation remains "
     "elevated and further tightening is needed.", "hawkish"),
    ("inflation pressures are intensifying and the committee is prepared to raise rates further.", "hawkish"),
    ("the committee decided to lower the target range as inflation has fallen and unemployment is rising.", "dovish"),
    ("economic activity has weakened considerably and further monetary easing will support the recovery.", "dovish"),
    ("the meeting was held in the offices of the board of governors in washington.", "neutral"),
]


def write_predictions(name: str, ids, preds, path: Path = PREDICTIONS) -> Path:
    """Add or replace one model's column in predictions_test.csv."""
    table = pd.read_csv(path) if path.exists() else pd.DataFrame({"id": load_test()["id"]})
    column = pd.Series(list(preds), index=list(ids))
    table[name] = table["id"].map(column)
    if table[name].isna().any():
        raise ValueError(f"{name}: missing predictions for {int(table[name].isna().sum())} test rows")
    table.to_csv(path, index=False)
    return path


def _device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def _batches(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def fomc_predict(texts: list[str]) -> list[str]:
    """FOMC-RoBERTa off the shelf; LABEL_0=dovish, LABEL_1=hawkish, LABEL_2=neutral = our LABELS order."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(FOMC_ROBERTA)
    model = AutoModelForSequenceClassification.from_pretrained(FOMC_ROBERTA, num_labels=3).to(_device()).eval()
    preds = []
    for batch in _batches([normalise(t) for t in texts], 64):
        enc = tokenizer(batch, truncation=True, max_length=MAX_LENGTH, padding=True, return_tensors="pt").to(_device())
        with torch.no_grad():
            preds += model(**enc).logits.argmax(-1).tolist()
    return [ID2LABEL[p] for p in preds]


def check_fomc_mapping() -> bool:
    preds = fomc_predict([s for s, _ in OBVIOUS])
    for (sentence, expected), pred in zip(OBVIOUS, preds):
        print(f"{'ok ' if pred == expected else 'XX '} expected {expected:8s} got {pred:8s} | {sentence[:70]}")
    ok = sum(p == e for (_, e), p in zip(OBVIOUS, preds))
    print(f"{ok}/5 as expected" + ("" if ok >= 4 else ": CHECK THE LABEL MAPPING before using FOMC-RoBERTa"))
    return ok >= 4


def embed(texts: list[str], model_name: str = BASE_MODEL) -> np.ndarray:
    """Mean-pooled last hidden states of a frozen encoder."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(_device()).eval()
    out = []
    for batch in _batches([normalise(t) for t in texts], 64):
        enc = tokenizer(batch, truncation=True, max_length=MAX_LENGTH, padding=True, return_tensors="pt").to(_device())
        with torch.no_grad():
            hidden = model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).float()
        out.append(((hidden * mask).sum(1) / mask.sum(1)).cpu().numpy())
    return np.concatenate(out)


def run(system: str, test: pd.DataFrame) -> list[str]:
    if system == "fomc_roberta":
        return fomc_predict(test["text"].tolist())
    if system == "base_probe":
        train, _ = load_llm_split()   # same training data as variant (a)
        model = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=SEED)
        model.fit(embed(train["text"].tolist()), train["label"])
        return list(model.predict(embed(test["text"].tolist())))
    if system in ("zero_shot", "llm_labeller"):
        from classifier.llm_label import label_rows
        role = "baseline" if system == "zero_shot" else "label"
        cache = HERE / f"llm_test_cache_{role}.csv"
        # Cached by normalised sentence, not by row number: still valid if human_test.csv changes.
        rows = test.assign(key=test["text"].map(match_key)).drop_duplicates("key")
        labelled = label_rows(rows, role, cache, key="key", extra=[])
        by_key = dict(zip(labelled["key"], labelled["label"]))
        keys = test["text"].map(match_key)
        missing = int((~keys.isin(by_key)).sum())
        if missing:
            raise SystemExit(f"{system}: {missing} test sentences still unlabelled, rerun to finish")
        return [by_key[k] for k in keys]
    raise ValueError(system)


SYSTEMS = ("base_probe", "zero_shot", "fomc_roberta", "llm_labeller")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--system", nargs="+", choices=SYSTEMS)
    parser.add_argument("--check-fomc-mapping", action="store_true")
    args = parser.parse_args()
    if args.check_fomc_mapping:
        check_fomc_mapping()
    test = load_test()
    for system in args.system or []:
        print(f"{system}: {write_predictions(system, test['id'], run(system, test))}")


if __name__ == "__main__":
    main()
