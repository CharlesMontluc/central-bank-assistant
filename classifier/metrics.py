"""Scores, bootstrap confidence intervals and paired bootstrap tests for the tone classifier."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from classifier.labels import LABELS

N_BOOTSTRAP = 1000
SEED = 42


def scores(y_true, y_pred) -> dict[str, float]:
    return {"accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)}


def confusion(y_true, y_pred) -> np.ndarray:
    """Rows: true label, columns: predicted label, in LABELS order."""
    return confusion_matrix(y_true, y_pred, labels=LABELS)


def bootstrap_ci(y_true, y_pred, metric: str = "macro_f1", n: int = N_BOOTSTRAP,
                 seed: int = SEED) -> tuple[float, float, float]:
    """(score, low, high): 95% percentile interval over test rows resampled with replacement."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    point = scores(y_true, y_pred)[metric]
    samples = [scores(y_true[idx], y_pred[idx])[metric]
               for idx in (rng.integers(0, len(y_true), len(y_true)) for _ in range(n))]
    low, high = np.percentile(samples, [2.5, 97.5])
    return point, float(low), float(high)


def paired_bootstrap(y_true, pred_a, pred_b, metric: str = "macro_f1", n: int = N_BOOTSTRAP,
                     seed: int = SEED) -> dict[str, float]:
    """Difference A - B on the same resampled rows, its 95% interval and a two-sided p-value.

    The p-value is the share of resamples where the difference has the opposite sign of the
    observed one, doubled (Koehn 2004 style); it is 0 when no resample flips the sign.
    """
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    rng = np.random.default_rng(seed)
    observed = scores(y_true, pred_a)[metric] - scores(y_true, pred_b)[metric]
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        diffs.append(scores(y_true[idx], pred_a[idx])[metric] - scores(y_true[idx], pred_b[idx])[metric])
    diffs = np.asarray(diffs)
    flipped = np.mean(diffs <= 0) if observed > 0 else np.mean(diffs >= 0)
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(observed), "low": float(low), "high": float(high),
            "p_value": float(min(1.0, 2 * flipped))}
