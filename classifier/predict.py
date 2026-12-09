"""Tone of sentences and documents, for the demo (part D). Interface of the handover, section 4.

    from classifier.predict import classify, document_tone
    classify(["The Committee anticipates that further tightening may be needed."])
    -> [{"label": "hawkish", "probs": {"hawkish": 0.95, "neutral": 0.03, "dovish": 0.02}}]
    document_tone(sentences)  -> (n_hawkish - n_dovish) / n_sentences, between -1 and 1

Model: the CLASSIFIER_MODEL environment variable (a Hugging Face Hub id, e.g. the group's fine-tuned
model, or a local folder). Unset: classifier/model/ if it exists, otherwise FOMC-RoBERTa off the
shelf, so the demo works before our model is pushed.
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


@functools.lru_cache(maxsize=2)
def _load(name: str):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=len(LABELS)).eval()
    return tokenizer, model.to("cuda" if torch.cuda.is_available() else "cpu")


def _probabilities(sentences: list[str], batch_size: int) -> list[list[float]]:
    """Softmax probabilities in LABELS order (dovish, hawkish, neutral) for each sentence."""
    import torch
    tokenizer, model = _load(model_name())
    out = []
    for i in range(0, len(sentences), batch_size):
        batch = [normalise(s) for s in sentences[i:i + batch_size]]
        enc = tokenizer(batch, truncation=True, max_length=MAX_LENGTH, padding=True,
                        return_tensors="pt").to(model.device)
        with torch.no_grad():
            out += model(**enc).logits.softmax(-1).cpu().tolist()
    return out


def classify(sentences: list[str], batch_size: int = 32) -> list[dict]:
    """One {"label", "probs"} dict per sentence; probs has the keys hawkish, neutral, dovish."""
    if not sentences:
        return []
    results = []
    for p in _probabilities(list(sentences), batch_size):
        probs = dict(zip(LABELS, p))
        results.append({"label": max(probs, key=probs.get),
                        "probs": {k: round(probs[k], 4) for k in ("hawkish", "neutral", "dovish")}})
    return results


def tone_score(labels: list[str]) -> float:
    """(n_hawkish - n_dovish) / n_sentences; 0.0 for no sentence."""
    if not labels:
        return 0.0
    return (labels.count("hawkish") - labels.count("dovish")) / len(labels)


def document_tone(sentences: list[str]) -> float:
    """Tone score of a document: (n_hawkish - n_dovish) / n_sentences, between -1 and 1."""
    return tone_score([r["label"] for r in classify(sentences)])
