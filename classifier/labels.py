"""Labels, class definitions and text normalisation shared by every model of part C.

Label order 0 dovish, 1 hawkish, 2 neutral is the one of Trillion Dollar Words and FOMC-RoBERTa
(LABEL_0=dovish, LABEL_1=hawkish, LABEL_2=neutral), so FOMC-RoBERTa outputs need no remapping.
"""
from __future__ import annotations

import re

LABELS = ["dovish", "hawkish", "neutral"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = dict(enumerate(LABELS))


def normalise(text: str) -> str:
    """Model input: lower-cased, single spaces. The WCB test text is lower-cased in the source data,
    so every model sees lower-cased text everywhere (training, test, demo)."""
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def match_key(text: str) -> str:
    """Key for comparing sentences across files (handover, section 3): lower-cased, punctuation and
    spaces removed."""
    return re.sub(r"[\W_]+", "", str(text).lower())


def parse_label(raw: str) -> str | None:
    """Map a one-word LLM answer to a label, or None when it names zero or several labels."""
    words = set(re.findall(r"[a-z]+", str(raw).lower()))
    found = [label for label in LABELS if label in words]
    return found[0] if len(found) == 1 else None


def best_device() -> str:
    """cuda (Colab), mps (Apple-silicon Mac) or cpu."""
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
