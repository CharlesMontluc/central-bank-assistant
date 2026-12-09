"""Tests for rag/metrics.py, with values worked out by hand."""
from __future__ import annotations

import math

import pytest

from rag import metrics

RANKED = ["a", "x", "b", "y", "c"]
GOLD = {"a", "b", "c", "d"}


def test_dedupe_keeps_first_rank():
    assert metrics.dedupe([("d", 1), ("d", 2), ("d", 1), ("e", 1)]) == [("d", 1), ("d", 2), ("e", 1)]


def test_hit_recall_mrr():
    assert metrics.hit_at_k(RANKED, GOLD, 1) == 1.0
    assert metrics.hit_at_k(["x", "y"], GOLD, 2) == 0.0
    assert metrics.recall_at_k(RANKED, GOLD, 3) == pytest.approx(2 / 3)    # capped at k: 2 of a possible 3
    assert metrics.recall_at_k(RANKED, GOLD, 10) == pytest.approx(3 / 4)   # 3 of the 4 gold
    assert metrics.recall_at_k(RANKED, set(), 5) == 0.0
    assert metrics.mrr_at_k(["x", "y", "b"], GOLD) == pytest.approx(1 / 3)
    assert metrics.mrr_at_k(["x"] * 12 + ["a"], GOLD, k=10) == 0.0


def test_ndcg_graded():
    gains = {"a": 2, "b": 1}
    assert metrics.ndcg_at_k(["a", "b"], gains) == pytest.approx(1.0)
    swapped = (1 + 2 / math.log2(3)) / (2 + 1 / math.log2(3))
    assert metrics.ndcg_at_k(["b", "a"], gains) == pytest.approx(swapped)
    assert metrics.ndcg_at_k(["x"], {}) == 0.0


def test_all_found_for_comparisons():
    assert metrics.all_found_at_k(["2024-06", "2024-06", "2024-07"], {"2024-06", "2024-07"}, 3) == 1.0
    assert metrics.all_found_at_k(["2024-06", "2024-06", "2024-07"], {"2024-06", "2024-07"}, 2) == 0.0
    assert metrics.all_found_at_k(["2024-06"], set(), 5) == 0.0


def test_wilson_matches_reference_values():
    low, high = metrics.wilson(15, 20)                  # 75% of 20: the classic example
    assert (round(low, 3), round(high, 3)) == (0.531, 0.888)
    assert metrics.wilson(0, 20)[0] == 0.0 and metrics.wilson(20, 20)[1] == 1.0
    assert metrics.wilson(0, 0) == (0.0, 1.0)


def test_paired_bootstrap_is_seeded_and_centred():
    a, b = [0, 0, 1, 1, 0, 1, 0, 1], [1, 0, 1, 1, 1, 1, 0, 1]
    mean, low, high = metrics.paired_bootstrap(a, b)
    assert mean == pytest.approx(0.25) and low <= mean <= high
    assert metrics.paired_bootstrap(a, b) == (mean, low, high)
    assert metrics.paired_bootstrap(a, a) == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        metrics.paired_bootstrap([1], [1, 2])


def test_cohen_kappa():
    assert metrics.cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    # 3 of 4 agree; P(1) is 0.5 and 0.75 -> chance agreement 0.5 -> kappa (0.75 - 0.5) / 0.5 = 0.5
    assert metrics.cohen_kappa([1, 1, 0, 0], [1, 1, 0, 1]) == pytest.approx(0.5)
    assert metrics.cohen_kappa([2, 2], [2, 2]) == 1.0
