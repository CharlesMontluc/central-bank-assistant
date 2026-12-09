"""Tone of sentences, for the demo (part D) and anyone else.

    from classifier.predict import predict
    predict(["The Committee anticipates that further tightening may be needed."])
    -> [{"label": "hawkish", "scores": {"dovish": 0.02, "hawkish": 0.95, "neutral": 0.03}}]

Which model: the CLASSIFIER_MODEL environment variable, a local folder or a Hugging Face Hub id
(e.g. our fine-tuned model once it is pushed). Unset: classifier/model/ if it exists, otherwise
FOMC-RoBERTa off the shelf, so the demo works before our model is trained.
"""
from __future__ import annotations

import functools
import os
from pathlib import Path

from classifier.labels import LABELS, normalise

LOCAL_MODEL = Path(__file__).resolve().parent / "model"
FALLBACK = "gtfintechlab/FOMC-RoBERTa"
MAX_LENGTH = 128


def model_name() -> str:
    return os.environ.get("CLASSIFIER_MODEL") or (str(LOCAL_MODEL) if LOCAL_MODEL.exists() else FALLBACK)


@functools.lru_cache(maxsize=1)
def _load(name: str):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=len(LABELS)).eval()
    return tokenizer, model.to("cuda" if torch.cuda.is_available() else "cpu")


def predict(sentences: list[str], batch_size: int = 32) -> list[dict]:
    """One {"label", "scores"} dict per sentence; scores are softmax probabilities in LABELS order."""
    import torch
    if not sentences:
        return []
    tokenizer, model = _load(model_name())
    out = []
    for i in range(0, len(sentences), batch_size):
        batch = [normalise(s) for s in sentences[i:i + batch_size]]
        enc = tokenizer(batch, truncation=True, max_length=MAX_LENGTH, padding=True,
                        return_tensors="pt").to(model.device)
        with torch.no_grad():
            probs = model(**enc).logits.softmax(-1).cpu().tolist()
        out += [{"label": LABELS[max(range(len(LABELS)), key=p.__getitem__)],
                 "scores": {label: round(v, 4) for label, v in zip(LABELS, p)}} for p in probs]
    return out
