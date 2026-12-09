# Retrieval evaluation: ablation (PRELIMINARY: generated items only, before the hand check is merged)

```json
{
 "run_at": "2026-12-09T16:35:48+00:00",
 "dev": "rag/dev/items.jsonl (provisional)",
 "items": 112,
 "answerable": 84,
 "arms": [
  "dense",
  "bm25",
  "rrf",
  "rerank",
  "filters_noperiods",
  "filters",
  "filters_rewrite"
 ],
 "judged_outside_pool": 56,
 "judge_api_calls": 56,
 "config": {
  "EMBED_MODEL": "BAAI/bge-small-en-v1.5",
  "EMBED_QUERY_PREFIX": "Represent this sentence for searching relevant passages: ",
  "EVAL_THREADS": 2,
  "EVAL_CANDIDATES": 20,
  "POOL_K": 10,
  "POOL_MEETING_K": 5,
  "RRF_K": 60,
  "HYBRID_CANDIDATES": 50,
  "RERANK_MODEL": "cross-encoder/ms-marco-MiniLM-L-6-v2",
  "RERANK_N": 20,
  "RERANK_MAX_LENGTH": 256
 }
}
```

| arm | n | hit@1 | hit@5 | recall@5 | recall@10 | mrr@10 | ndcg@10 | doc_hit@5 | both_meetings@5 | hit@5 95% CI | recall@10 95% CI | doc_hit@5 95% CI | p50_s | p95_s | compared_with | Δhit@5 | Δrecall@10 | Δdoc_hit@5 | Δndcg@10 | unjudged_top10_before |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | 84 | 0.238 | 0.524 | 0.243 | 0.273 | 0.363 | 0.675 | 0.643 | 0.0 | [0.417, 0.631] | [0.211, 0.340] | [0.536, 0.738] | 0.008 | 0.009 |  |  |  |  |  | 0.0 |
| bm25 | 84 | 0.417 | 0.607 | 0.3 | 0.35 | 0.493 | 0.682 | 0.762 | 0.143 | [0.500, 0.714] | [0.277, 0.426] | [0.667, 0.845] | 0.006 | 0.008 | dense | +0.083 [-0.048, +0.202] | +0.077 [+0.006, +0.149] | +0.119 [+0.000, +0.238] | +0.007 [-0.024, +0.039] | 0.0 |
| rrf | 84 | 0.381 | 0.619 | 0.303 | 0.351 | 0.497 | 0.701 | 0.75 | 0.143 | [0.512, 0.726] | [0.283, 0.422] | [0.655, 0.833] | 0.016 | 0.019 | bm25 | +0.012 [-0.083, +0.107] | +0.001 [-0.049, +0.052] | -0.012 [-0.095, +0.071] | +0.019 [-0.002, +0.041] | 0.0 |
| rerank | 84 | 0.5 | 0.798 | 0.41 | 0.427 | 0.62 | 0.746 | 0.881 | 0.143 | [0.702, 0.881] | [0.353, 0.502] | [0.810, 0.940] | 0.245 | 0.252 | rrf | +0.179 [+0.083, +0.274] | +0.075 [+0.035, +0.123] | +0.131 [+0.048, +0.214] | +0.045 [+0.028, +0.064] | 0.012 |
| filters_noperiods | 84 | 0.762 | 0.952 | 0.692 | 0.739 | 0.845 | 0.878 | 0.988 | 0.429 | [0.905, 0.988] | [0.672, 0.804] | [0.964, 1.000] | 0.246 | 0.27 | rerank | +0.155 [+0.071, +0.250] | +0.313 [+0.238, +0.389] | +0.107 [+0.036, +0.190] | +0.131 [+0.106, +0.158] | 0.03 |
| filters | 84 | 0.798 | 0.94 | 0.736 | 0.778 | 0.863 | 0.897 | 0.976 | 0.429 | [0.881, 0.988] | [0.716, 0.837] | [0.940, 1.000] | 0.252 | 0.28 | filters_noperiods | -0.012 [-0.060, +0.024] | +0.039 [+0.005, +0.077] | -0.012 [-0.036, +0.000] | +0.019 [+0.002, +0.039] | 0.0 |
| filters_rewrite | 84 | 0.821 | 0.964 | 0.75 | 0.822 | 0.888 | 0.91 | 0.976 | 0.5 | [0.917, 1.000] | [0.769, 0.872] | [0.940, 1.000] | 0.272 | 0.317 | filters | +0.024 [+0.000, +0.060] | +0.043 [+0.015, +0.074] | +0.000 [+0.000, +0.000] | +0.013 [+0.003, +0.025] | 0.025 |

## Every arm against dense

| arm | compared_with | n | Δhit@5 | Δrecall@10 | Δdoc_hit@5 | Δndcg@10 |
|---|---|---|---|---|---|---|
| bm25 | dense | 84 | +0.083 [-0.048, +0.202] | +0.077 [+0.006, +0.149] | +0.119 [+0.000, +0.238] | +0.007 [-0.024, +0.039] |
| rrf | dense | 84 | +0.095 [+0.000, +0.190] | +0.079 [+0.025, +0.131] | +0.107 [+0.012, +0.202] | +0.026 [+0.005, +0.047] |
| rerank | dense | 84 | +0.274 [+0.167, +0.381] | +0.154 [+0.100, +0.212] | +0.238 [+0.143, +0.345] | +0.071 [+0.050, +0.093] |
| filters_noperiods | dense | 84 | +0.429 [+0.310, +0.548] | +0.467 [+0.392, +0.541] | +0.345 [+0.238, +0.452] | +0.202 [+0.175, +0.229] |
| filters | dense | 84 | +0.417 [+0.298, +0.536] | +0.505 [+0.432, +0.578] | +0.333 [+0.226, +0.440] | +0.222 [+0.194, +0.249] |
| filters_rewrite | dense | 84 | +0.440 [+0.321, +0.560] | +0.549 [+0.474, +0.622] | +0.333 [+0.226, +0.440] | +0.235 [+0.206, +0.263] |

## rerank vs rrf per question type

| arm | compared_with | qtype | n | Δhit@5 | Δrecall@10 | Δdoc_hit@5 | Δndcg@10 |
|---|---|---|---|---|---|---|---|
| rerank | rrf | comparison | 14 | +0.286 [+0.071, +0.500] | +0.086 [+0.010, +0.178] | +0.143 [+0.000, +0.357] | +0.066 [+0.024, +0.113] |
| rerank | rrf | dated | 16 | +0.250 [+0.062, +0.500] | +0.128 [+0.034, +0.261] | +0.188 [+0.000, +0.375] | +0.048 [+0.010, +0.097] |
| rerank | rrf | fact | 20 | +0.100 [-0.100, +0.300] | +0.057 [-0.020, +0.172] | +0.050 [-0.100, +0.250] | +0.016 [-0.004, +0.039] |
| rerank | rrf | number | 18 | +0.278 [+0.111, +0.500] | +0.088 [+0.009, +0.213] | +0.167 [+0.000, +0.333] | +0.059 [+0.024, +0.097] |
| rerank | rrf | vague | 16 | +0.000 [-0.188, +0.188] | +0.024 [-0.023, +0.072] | +0.125 [-0.125, +0.375] | +0.045 [-0.003, +0.101] |

## By stratum

| stratum | value | arm | n | hit@5 | recall@10 | doc_hit@5 | ndcg@10 |
|---|---|---|---|---|---|---|---|
| kind | comparison | bm25 | 14 | 0.5 | 0.298 | 0.929 | 0.633 |
| kind | single | bm25 | 70 | 0.629 | 0.36 | 0.729 | 0.692 |
| kind | comparison | dense | 14 | 0.357 | 0.12 | 0.714 | 0.607 |
| kind | single | dense | 70 | 0.557 | 0.303 | 0.629 | 0.689 |
| kind | comparison | filters | 14 | 0.857 | 0.568 | 1.0 | 0.808 |
| kind | single | filters | 70 | 0.957 | 0.82 | 0.971 | 0.915 |
| kind | comparison | filters_noperiods | 14 | 0.857 | 0.568 | 1.0 | 0.808 |
| kind | single | filters_noperiods | 70 | 0.971 | 0.774 | 0.986 | 0.891 |
| kind | comparison | filters_rewrite | 14 | 1.0 | 0.677 | 1.0 | 0.836 |
| kind | single | filters_rewrite | 70 | 0.957 | 0.851 | 0.971 | 0.925 |
| kind | comparison | rerank | 14 | 0.714 | 0.333 | 0.929 | 0.695 |
| kind | single | rerank | 70 | 0.814 | 0.446 | 0.871 | 0.757 |
| kind | comparison | rrf | 14 | 0.429 | 0.247 | 0.786 | 0.629 |
| kind | single | rrf | 70 | 0.657 | 0.372 | 0.743 | 0.716 |
| qtype | comparison | bm25 | 14 | 0.5 | 0.298 | 0.929 | 0.633 |
| qtype | dated | bm25 | 16 | 0.625 | 0.355 | 0.75 | 0.694 |
| qtype | fact | bm25 | 20 | 0.8 | 0.461 | 0.8 | 0.779 |
| qtype | number | bm25 | 18 | 0.667 | 0.436 | 0.778 | 0.759 |
| qtype | vague | bm25 | 16 | 0.375 | 0.155 | 0.562 | 0.507 |
| qtype | comparison | dense | 14 | 0.357 | 0.12 | 0.714 | 0.607 |
| qtype | dated | dense | 16 | 0.625 | 0.325 | 0.75 | 0.695 |
| qtype | fact | dense | 20 | 0.85 | 0.461 | 0.9 | 0.759 |
| qtype | number | dense | 18 | 0.333 | 0.28 | 0.389 | 0.717 |
| qtype | vague | dense | 16 | 0.375 | 0.11 | 0.438 | 0.563 |
| qtype | comparison | filters | 14 | 0.857 | 0.568 | 1.0 | 0.808 |
| qtype | dated | filters | 16 | 1.0 | 0.852 | 1.0 | 0.926 |
| qtype | fact | filters | 20 | 0.95 | 0.829 | 0.95 | 0.94 |
| qtype | number | filters | 18 | 1.0 | 0.974 | 1.0 | 0.961 |
| qtype | vague | filters | 16 | 0.875 | 0.604 | 0.938 | 0.819 |
| qtype | comparison | filters_noperiods | 14 | 0.857 | 0.568 | 1.0 | 0.808 |
| qtype | dated | filters_noperiods | 16 | 1.0 | 0.852 | 1.0 | 0.926 |
| qtype | fact | filters_noperiods | 20 | 0.95 | 0.829 | 0.95 | 0.94 |
| qtype | number | filters_noperiods | 18 | 1.0 | 0.974 | 1.0 | 0.961 |
| qtype | vague | filters_noperiods | 16 | 0.938 | 0.401 | 1.0 | 0.717 |
| qtype | comparison | filters_rewrite | 14 | 1.0 | 0.677 | 1.0 | 0.836 |
| qtype | dated | filters_rewrite | 16 | 1.0 | 0.884 | 1.0 | 0.931 |
| qtype | fact | filters_rewrite | 20 | 0.95 | 0.839 | 0.95 | 0.94 |
| qtype | number | filters_rewrite | 18 | 1.0 | 0.983 | 1.0 | 0.964 |
| qtype | vague | filters_rewrite | 16 | 0.875 | 0.682 | 0.938 | 0.855 |
| qtype | comparison | rerank | 14 | 0.714 | 0.333 | 0.929 | 0.695 |
| qtype | dated | rerank | 16 | 1.0 | 0.462 | 1.0 | 0.761 |
| qtype | fact | rerank | 20 | 0.95 | 0.61 | 0.95 | 0.839 |
| qtype | number | rerank | 18 | 0.722 | 0.49 | 0.778 | 0.807 |
| qtype | vague | rerank | 16 | 0.562 | 0.174 | 0.75 | 0.592 |
| qtype | comparison | rrf | 14 | 0.429 | 0.247 | 0.786 | 0.629 |
| qtype | dated | rrf | 16 | 0.75 | 0.335 | 0.812 | 0.713 |
| qtype | fact | rrf | 20 | 0.85 | 0.553 | 0.9 | 0.824 |
| qtype | number | rrf | 18 | 0.444 | 0.402 | 0.611 | 0.748 |
| qtype | vague | rrf | 16 | 0.562 | 0.15 | 0.625 | 0.547 |
| origin | generated | bm25 | 84 | 0.607 | 0.35 | 0.762 | 0.682 |
| origin | generated | dense | 84 | 0.524 | 0.273 | 0.643 | 0.675 |
| origin | generated | filters | 84 | 0.94 | 0.778 | 0.976 | 0.897 |
| origin | generated | filters_noperiods | 84 | 0.952 | 0.739 | 0.988 | 0.878 |
| origin | generated | filters_rewrite | 84 | 0.964 | 0.822 | 0.976 | 0.91 |
| origin | generated | rerank | 84 | 0.798 | 0.427 | 0.881 | 0.746 |
| origin | generated | rrf | 84 | 0.619 | 0.351 | 0.75 | 0.701 |
| bank | ecb | bm25 | 43 | 0.628 | 0.36 | 0.814 | 0.709 |
| bank | fed | bm25 | 41 | 0.585 | 0.34 | 0.707 | 0.655 |
| bank | ecb | dense | 43 | 0.535 | 0.288 | 0.698 | 0.684 |
| bank | fed | dense | 41 | 0.512 | 0.257 | 0.585 | 0.666 |
| bank | ecb | filters | 43 | 0.93 | 0.752 | 1.0 | 0.888 |
| bank | fed | filters | 41 | 0.951 | 0.806 | 0.951 | 0.906 |
| bank | ecb | filters_noperiods | 43 | 0.953 | 0.705 | 1.0 | 0.861 |
| bank | fed | filters_noperiods | 41 | 0.951 | 0.775 | 0.976 | 0.895 |
| bank | ecb | filters_rewrite | 43 | 0.977 | 0.808 | 1.0 | 0.904 |
| bank | fed | filters_rewrite | 41 | 0.951 | 0.836 | 0.951 | 0.917 |
| bank | ecb | rerank | 43 | 0.907 | 0.432 | 0.93 | 0.759 |
| bank | fed | rerank | 41 | 0.683 | 0.422 | 0.829 | 0.733 |
| bank | ecb | rrf | 43 | 0.744 | 0.404 | 0.884 | 0.734 |
| bank | fed | rrf | 41 | 0.488 | 0.297 | 0.61 | 0.667 |
| copies_source | False | bm25 | 76 | 0.566 | 0.335 | 0.737 | 0.673 |
| copies_source | True | bm25 | 8 | 1.0 | 0.49 | 1.0 | 0.768 |
| copies_source | False | dense | 76 | 0.474 | 0.246 | 0.605 | 0.66 |
| copies_source | True | dense | 8 | 1.0 | 0.526 | 1.0 | 0.821 |
| copies_source | False | filters | 76 | 0.934 | 0.764 | 0.974 | 0.889 |
| copies_source | True | filters | 8 | 1.0 | 0.914 | 1.0 | 0.974 |
| copies_source | False | filters_noperiods | 76 | 0.947 | 0.721 | 0.987 | 0.867 |
| copies_source | True | filters_noperiods | 8 | 1.0 | 0.914 | 1.0 | 0.974 |
| copies_source | False | filters_rewrite | 76 | 0.961 | 0.818 | 0.974 | 0.905 |
| copies_source | True | filters_rewrite | 8 | 1.0 | 0.859 | 1.0 | 0.958 |
| copies_source | False | rerank | 76 | 0.776 | 0.403 | 0.868 | 0.732 |
| copies_source | True | rerank | 8 | 1.0 | 0.656 | 1.0 | 0.88 |
| copies_source | False | rrf | 76 | 0.579 | 0.319 | 0.724 | 0.685 |
| copies_source | True | rrf | 8 | 1.0 | 0.658 | 1.0 | 0.852 |
