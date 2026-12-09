"""Labels and text normalisation shared by every model of part C.

The label order is the one of Trillion Dollar Words and FOMC-RoBERTa (0 dovish, 1 hawkish,
2 neutral), so the off-the-shelf FOMC-RoBERTa outputs need no remapping.

Every input is lower-cased before it reaches a model: the WCB sentences (including all 300 ECB test
sentences) are lower-cased in the source data while our corpus is not, and a model trained on cased
text would otherwise be penalised on the test set for casing alone.
"""
from __future__ import annotations

import re

LABELS = ["dovish", "hawkish", "neutral"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = dict(enumerate(LABELS))


def normalise(text: str) -> str:
    """Lower-case and collapse whitespace: the single input format of every classifier."""
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def parse_label(raw: str) -> str | None:
    """Map a free-text LLM answer to a label, or None when it names zero or several labels."""
    words = set(re.findall(r"[a-z]+", str(raw).lower()))
    found = [label for label in LABELS if label in words]
    return found[0] if len(found) == 1 else None
