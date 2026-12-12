"""Retrieval metrics and intervals (pure). Gold and results are compared at paragraph level.

A retrieved passage counts for its paragraph (chunks of one paragraph collapse to the first one ranked),
the same unit as the gold of the dev and test questions: {"doc_id", "paragraph", "hash"}.
"""
from __future__ import annotations

import math
import random
from collections.abc import Hashable, Sequence

Key = tuple[str, int]   # (doc_id, paragraph)


def dedupe(keys: Sequence[Hashable]) -> list:
    """Keep the first occurrence of each key, in rank order."""
    seen, out = set(), []
    for key in keys:
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


def hit_at_k(ranked: Sequence[Hashable], gold: set, k: int) -> float:
    return float(any(key in gold for key in ranked[:k]))


def recall_at_k(ranked: Sequence[Hashable], gold: set, k: int) -> float:
    """Share of the gold found in the top k, out of what k can hold: |gold in top k| / min(k, |gold|)."""
    if not gold:
        return 0.0
    return sum(key in gold for key in ranked[:k]) / min(k, len(gold))


def mrr_at_k(ranked: Sequence[Hashable], gold: set, k: int = 10) -> float:
    for rank, key in enumerate(ranked[:k], 1):
        if key in gold:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: Sequence[Hashable], gains: dict, k: int = 10) -> float:
    """Graded nDCG: gains are the judge's grades (2 = answers, 1 = on topic); unjudged keys gain 0."""
    dcg = sum(gains.get(key, 0) / math.log2(rank + 1) for rank, key in enumerate(ranked[:k], 1))
    ideal = sorted(gains.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(rank + 1) for rank, g in enumerate(ideal, 1))
    return dcg / idcg if idcg > 0 else 0.0


def all_found_at_k(ranked: Sequence[Hashable], required: set, k: int) -> float:
    """1 if every required value (e.g. both meetings of a comparison) appears in the top k."""
    return float(bool(required) and required <= set(ranked[:k]))


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval of a proportion (well-behaved for small n, e.g. 20 test questions)."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n_boot: int = 10_000,
                     seed: int = 42) -> tuple[float, float, float]:
    """Mean of b - a over the same questions, with a 95% percentile interval from resampling questions."""
    if len(a) != len(b) or not a:
        raise ValueError("paired_bootstrap needs two non-empty lists of the same length")
    diffs = [y - x for x, y in zip(a, b)]
    rng, n = random.Random(seed), len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return (sum(diffs) / n, means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1])


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """Agreement beyond chance between two raters on the same items."""
    if len(a) != len(b) or not a:
        raise ValueError("cohen_kappa needs two non-empty lists of the same length")
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    labels = set(a) | set(b)
    expected = sum((list(a).count(c) / n) * (list(b).count(c) / n) for c in labels)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)
