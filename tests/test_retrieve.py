"""Tests for rag/retrieve.py fusion and reranking, and the latency rule of rag/bench_latency.py."""
from __future__ import annotations

import pytest

from rag import bench_latency, config
from rag.retrieve import Hit, SearchIndex, rerank, rrf_fuse, tokenize

INDEX_BUILT = (config.INDEX_DIR / config.INDEX_FILE).exists()


def test_rrf_sums_reciprocal_ranks():
    dense = [Hit(7, 0.9), Hit(3, 0.8), Hit(5, 0.1)]
    bm25 = [Hit(3, 12.0), Hit(9, 4.0)]
    fused = rrf_fuse([dense, bm25], k=60)
    assert [h.row for h in fused] == [3, 7, 9, 5]          # 3 is 2nd + 1st; 7 is 1st only; 9 2nd; 5 3rd
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1].score == pytest.approx(1 / 61)
    assert rrf_fuse([]) == []


def test_rrf_breaks_ties_by_row():
    assert [h.row for h in rrf_fuse([[Hit(4, 1.0)], [Hit(2, 1.0)]])] == [2, 4]


class FakeReranker:
    def __init__(self):
        self.calls = []

    def predict(self, pairs, batch_size, show_progress_bar):
        self.calls.append(pairs)
        return [len(text) / 100 for _, text in pairs]      # longer text = more relevant, in [0, 1]


def test_rerank_reorders_the_first_n_only():
    texts = ["[t] a", "[t] much longer text", "[t] mid text", "[t] the longest text of all here"]
    fake = FakeReranker()
    index = SearchIndex(passages=None, vectors=None, bm25=None, embedder=None, texts=texts, reranker=fake)
    hits = [Hit(0, 0.5), Hit(1, 0.4), Hit(2, 0.3), Hit(3, 0.2)]
    out = rerank(index, "q", hits, top_n=3)
    assert [h.row for h in out] == [1, 2, 0]               # row 3 was beyond top_n
    assert fake.calls == [[("q", texts[0]), ("q", texts[1]), ("q", texts[2])]]
    assert rerank(index, "q", [], top_n=3) == []


def test_tokenize_keeps_numbers_and_negations():
    assert tokenize("The rate was NOT raised to 4.25 percent in 2024.") == ["rate", "not", "raised", "4.25",
                                                                            "percent", "2024"]


@pytest.mark.parametrize("p95_30, p95_20, keep, colab", [(0.8, 0.5, 30, False), (2.4, 1.7, 30, True),
                                                        (3.5, 2.6, 20, True), (4.0, 3.2, 0, True)])
def test_reranker_rule(p95_30, p95_20, keep, colab):
    decision = bench_latency.reranker_rule(p95_30, p95_20)
    assert decision["rerank_n"] == keep and decision["colab_benchmark_needed"] is colab


def test_stats():
    assert bench_latency.stats([1.0, 2.0, 3.0, 4.0]) == {"n": 4, "p50": 2.5, "p95": 3.85, "max": 4.0}


@pytest.mark.network
@pytest.mark.integration
@pytest.mark.skipif(not INDEX_BUILT, reason="run `python -m rag.build_index` first")
def test_real_reranker_scores_are_probabilities_and_find_the_dollar_roll_passage():
    from rag.retrieve import hybrid_search, load_index

    index = load_index(with_reranker=True)
    query = "Which transactions involving agency MBS dollar rolls and coupon swaps was the Desk directed to engage in?"
    hits = rerank(index, query, hybrid_search(index, query, config.RERANK_N))
    assert len(hits) == config.RERANK_N
    assert all(0.0 <= h.score <= 1.0 for h in hits)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    assert "dollar roll" in index.passages.at[hits[0].row, "text"].lower()


def test_variant_times_report_load_rerank_and_decision(monkeypatch):
    calls = []

    class Fake:
        def predict(self, pairs, batch_size=32, show_progress_bar=False):
            calls.append(len(pairs))
            return [0.5] * len(pairs)

    monkeypatch.setattr(bench_latency, "load_reranker", lambda max_length, model, int8: Fake())
    monkeypatch.setattr(bench_latency, "hybrid_search", lambda index, q, n: [Hit(i, 1.0) for i in range(n)])
    index = SearchIndex(passages=None, vectors=None, bm25=None, embedder=None, texts=["t"] * 30)
    out = bench_latency.variant_times(index, ["q1", "q2"], ["minilm15_128"])
    assert out["minilm15_128"]["rerank_s"]["n"] == 2 and out["minilm15_128"]["rerank_p95_within_3s"] is True
    assert calls == [1, 15, 15]                       # warm-up, then 15 passages per question
