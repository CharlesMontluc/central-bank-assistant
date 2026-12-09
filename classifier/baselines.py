"""Baselines of part C. Each one writes classifier/predictions/<system>.csv (id, pred) on the human test set.

    majority      always the most frequent training label                           (CPU, instant)
    tfidf         TF-IDF word 1-2 grams + logistic regression, trained on human_train (CPU, seconds)
    fomc_roberta  gtfintechlab/FOMC-RoBERTa off the shelf, trained on Fed text only (GPU advised)
    probe         frozen roberta-base, mean-pooled embeddings + logistic regression (GPU advised)

The zero-shot LLM and the LLM labeller are in classifier/zero_shot.py and classifier/label_with_llm.py.

Usage:
    python -m classifier.baselines --system majority tfidf
    python -m classifier.baselines --system fomc_roberta probe
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from classifier.data import load_test, load_train_val
from classifier.labels import ID2LABEL, normalise

PREDICTIONS = Path(__file__).resolve().parent / "predictions"
FOMC_ROBERTA = "gtfintechlab/FOMC-RoBERTa"
PROBE_ENCODER = "roberta-base"
MAX_LENGTH = 128
SEED = 42


def majority(train: pd.DataFrame, test: pd.DataFrame) -> list[str]:
    return [train["label"].mode()[0]] * len(test)


def tfidf(train: pd.DataFrame, test: pd.DataFrame) -> list[str]:
    vectoriser = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    x_train = vectoriser.fit_transform(train["text"].map(normalise))
    model = LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced", random_state=SEED)
    model.fit(x_train, train["label"])
    return list(model.predict(vectoriser.transform(test["text"].map(normalise))))


def fomc_roberta(train: pd.DataFrame, test: pd.DataFrame) -> list[str]:
    """Off-the-shelf FOMC-RoBERTa. Its output ids follow our LABELS order (0 dovish, 1 hawkish, 2 neutral)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(FOMC_ROBERTA)
    model = AutoModelForSequenceClassification.from_pretrained(FOMC_ROBERTA, num_labels=3).to(_device()).eval()
    preds = []
    for batch in _batches(test["text"].map(normalise).tolist(), 64):
        enc = tokenizer(batch, truncation=True, max_length=MAX_LENGTH, padding=True, return_tensors="pt").to(_device())
        with torch.no_grad():
            preds += model(**enc).logits.argmax(-1).tolist()
    return [ID2LABEL[p] for p in preds]


def probe(train: pd.DataFrame, test: pd.DataFrame) -> list[str]:
    """Linear probe: what a frozen general-purpose encoder already knows about tone."""
    x_train, x_test = embed(train["text"].tolist()), embed(test["text"].tolist())
    model = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced", random_state=SEED)
    model.fit(x_train, train["label"])
    return list(model.predict(x_test))


def embed(texts: list[str], model_name: str = PROBE_ENCODER) -> np.ndarray:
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


SYSTEMS = {"majority": majority, "tfidf": tfidf, "fomc_roberta": fomc_roberta, "probe": probe}


def write_predictions(system: str, test: pd.DataFrame, preds: list[str], out_dir: Path = PREDICTIONS) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{system}.csv"
    pd.DataFrame({"id": test["id"], "pred": preds}).to_csv(path, index=False)
    return path


def _device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def _batches(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--system", nargs="+", required=True, choices=sorted(SYSTEMS))
    args = parser.parse_args()
    train, _ = load_train_val(source="human")
    test = load_test()
    for system in args.system:
        path = write_predictions(system, test, SYSTEMS[system](train, test))
        print(f"{system}: {path}")


if __name__ == "__main__":
    main()
