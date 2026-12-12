# Retrieval evaluation: ablation

```json
{
 "run_at": "2026-12-11T10:32:37+00:00",
 "dev": "rag/dev_questions.jsonl",
 "items": 109,
 "answerable": 83,
 "arms": [
  "dense",
  "bm25",
  "rrf",
  "rerank",
  "filters_v1",
  "filters",
  "filters_rewrite"
 ],
 "judged_outside_pool": 96,
 "judge_api_calls": 96,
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
| dense | 83 | 0.241 | 0.53 | 0.244 | 0.273 | 0.371 | 0.676 | 0.639 | 0.0 | [0.422, 0.639] | [0.212, 0.339] | [0.530, 0.735] | 0.008 | 0.012 |  |  |  |  |  | 0.029 |
| bm25 | 83 | 0.422 | 0.614 | 0.297 | 0.353 | 0.498 | 0.681 | 0.747 | 0.154 | [0.506, 0.723] | [0.279, 0.431] | [0.651, 0.831] | 0.006 | 0.009 | dense | +0.084 [-0.036, +0.205] | +0.080 [+0.007, +0.154] | +0.108 [-0.012, +0.241] | +0.005 [-0.028, +0.038] | 0.031 |
| rrf | 83 | 0.386 | 0.639 | 0.309 | 0.353 | 0.503 | 0.7 | 0.759 | 0.154 | [0.530, 0.735] | [0.283, 0.425] | [0.663, 0.843] | 0.016 | 0.019 | bm25 | +0.024 [-0.072, +0.120] | +0.000 [-0.051, +0.052] | +0.012 [-0.072, +0.096] | +0.020 [-0.002, +0.041] | 0.023 |
| rerank | 83 | 0.506 | 0.795 | 0.413 | 0.428 | 0.625 | 0.747 | 0.88 | 0.154 | [0.699, 0.880] | [0.354, 0.503] | [0.807, 0.940] | 0.249 | 0.267 | rrf | +0.157 [+0.060, +0.253] | +0.075 [+0.034, +0.124] | +0.120 [+0.036, +0.205] | +0.046 [+0.028, +0.065] | 0.028 |
| filters_v1 | 83 | 0.807 | 0.952 | 0.728 | 0.779 | 0.87 | 0.895 | 0.976 | 0.538 | [0.904, 0.988] | [0.720, 0.837] | [0.940, 1.000] | 0.249 | 0.282 | rerank | +0.157 [+0.060, +0.265] | +0.351 [+0.267, +0.433] | +0.096 [+0.024, +0.181] | +0.148 [+0.115, +0.181] | 0.029 |
| filters | 83 | 0.831 | 0.976 | 0.75 | 0.803 | 0.897 | 0.902 | 1.0 | 0.538 | [0.940, 1.000] | [0.750, 0.855] | [1.000, 1.000] | 0.251 | 0.275 | filters_v1 | +0.024 [-0.024, +0.072] | +0.023 [-0.002, +0.056] | +0.024 [+0.000, +0.060] | +0.007 [-0.003, +0.018] | 0.031 |
| filters_rewrite | 83 | 0.855 | 1.0 | 0.758 | 0.831 | 0.918 | 0.911 | 1.0 | 0.615 | [1.000, 1.000] | [0.781, 0.878] | [1.000, 1.000] | 0.265 | 0.641 | filters | +0.024 [+0.000, +0.060] | +0.028 [+0.003, +0.054] | +0.000 [+0.000, +0.000] | +0.009 [-0.000, +0.020] | 0.045 |

## Every arm against dense

| arm | compared_with | n | Δhit@5 | Δrecall@10 | Δdoc_hit@5 | Δndcg@10 |
|---|---|---|---|---|---|---|
| bm25 | dense | 83 | +0.084 [-0.036, +0.205] | +0.080 [+0.007, +0.154] | +0.108 [-0.012, +0.241] | +0.005 [-0.028, +0.038] |
| rrf | dense | 83 | +0.108 [+0.012, +0.205] | +0.080 [+0.024, +0.132] | +0.120 [+0.024, +0.217] | +0.024 [+0.002, +0.046] |
| rerank | dense | 83 | +0.265 [+0.157, +0.373] | +0.155 [+0.101, +0.212] | +0.241 [+0.145, +0.349] | +0.070 [+0.050, +0.092] |
| filters_v1 | dense | 83 | +0.422 [+0.313, +0.542] | +0.506 [+0.430, +0.581] | +0.337 [+0.229, +0.446] | +0.219 [+0.190, +0.247] |
| filters | dense | 83 | +0.446 [+0.337, +0.554] | +0.529 [+0.462, +0.597] | +0.361 [+0.265, +0.470] | +0.225 [+0.197, +0.253] |
| filters_rewrite | dense | 83 | +0.470 [+0.361, +0.578] | +0.557 [+0.488, +0.626] | +0.361 [+0.265, +0.470] | +0.234 [+0.204, +0.263] |

## rerank vs rrf per question type

| arm | compared_with | qtype | n | Δhit@5 | Δrecall@10 | Δdoc_hit@5 | Δndcg@10 |
|---|---|---|---|---|---|---|---|
| rerank | rrf | comparison | 13 | +0.231 [+0.000, +0.462] | +0.092 [+0.010, +0.186] | +0.154 [+0.000, +0.385] | +0.081 [+0.034, +0.130] |
| rerank | rrf | dated | 16 | +0.250 [+0.062, +0.500] | +0.128 [+0.034, +0.261] | +0.188 [+0.000, +0.375] | +0.046 [+0.007, +0.095] |
| rerank | rrf | fact | 20 | +0.100 [-0.100, +0.300] | +0.052 [-0.032, +0.172] | +0.050 [-0.100, +0.250] | +0.015 [-0.008, +0.040] |
| rerank | rrf | number | 18 | +0.278 [+0.111, +0.500] | +0.088 [+0.009, +0.213] | +0.167 [+0.000, +0.333] | +0.059 [+0.024, +0.097] |
| rerank | rrf | vague | 16 | -0.062 [-0.250, +0.125] | +0.022 [-0.023, +0.069] | +0.062 [-0.125, +0.250] | +0.043 [-0.004, +0.098] |

## By stratum

| stratum | value | arm | n | hit@5 | recall@10 | doc_hit@5 | ndcg@10 |
|---|---|---|---|---|---|---|---|
| kind | comparison | bm25 | 13 | 0.538 | 0.308 | 0.846 | 0.62 |
| kind | single | bm25 | 70 | 0.629 | 0.361 | 0.729 | 0.692 |
| kind | comparison | dense | 13 | 0.385 | 0.129 | 0.692 | 0.61 |
| kind | single | dense | 70 | 0.557 | 0.3 | 0.629 | 0.689 |
| kind | comparison | filters | 13 | 0.923 | 0.661 | 1.0 | 0.831 |
| kind | single | filters | 70 | 0.986 | 0.829 | 1.0 | 0.915 |
| kind | comparison | filters_rewrite | 13 | 1.0 | 0.701 | 1.0 | 0.843 |
| kind | single | filters_rewrite | 70 | 1.0 | 0.855 | 1.0 | 0.923 |
| kind | comparison | filters_v1 | 13 | 0.923 | 0.661 | 1.0 | 0.831 |
| kind | single | filters_v1 | 70 | 0.957 | 0.801 | 0.971 | 0.907 |
| kind | comparison | rerank | 13 | 0.692 | 0.346 | 0.923 | 0.693 |
| kind | single | rerank | 70 | 0.814 | 0.444 | 0.871 | 0.757 |
| kind | comparison | rrf | 13 | 0.462 | 0.253 | 0.769 | 0.612 |
| kind | single | rrf | 70 | 0.671 | 0.372 | 0.757 | 0.717 |
| qtype | comparison | bm25 | 13 | 0.538 | 0.308 | 0.846 | 0.62 |
| qtype | dated | bm25 | 16 | 0.625 | 0.355 | 0.75 | 0.694 |
| qtype | fact | bm25 | 20 | 0.8 | 0.471 | 0.8 | 0.781 |
| qtype | number | bm25 | 18 | 0.667 | 0.436 | 0.778 | 0.759 |
| qtype | vague | bm25 | 16 | 0.375 | 0.147 | 0.562 | 0.505 |
| qtype | comparison | dense | 13 | 0.385 | 0.129 | 0.692 | 0.61 |
| qtype | dated | dense | 16 | 0.625 | 0.325 | 0.75 | 0.695 |
| qtype | fact | dense | 20 | 0.85 | 0.45 | 0.9 | 0.759 |
| qtype | number | dense | 18 | 0.333 | 0.28 | 0.389 | 0.717 |
| qtype | vague | dense | 16 | 0.375 | 0.11 | 0.438 | 0.561 |
| qtype | comparison | filters | 13 | 0.923 | 0.661 | 1.0 | 0.831 |
| qtype | dated | filters | 16 | 1.0 | 0.852 | 1.0 | 0.92 |
| qtype | fact | filters | 20 | 1.0 | 0.793 | 1.0 | 0.914 |
| qtype | number | filters | 18 | 1.0 | 0.974 | 1.0 | 0.961 |
| qtype | vague | filters | 16 | 0.938 | 0.688 | 1.0 | 0.858 |
| qtype | comparison | filters_rewrite | 13 | 1.0 | 0.701 | 1.0 | 0.843 |
| qtype | dated | filters_rewrite | 16 | 1.0 | 0.884 | 1.0 | 0.927 |
| qtype | fact | filters_rewrite | 20 | 1.0 | 0.809 | 1.0 | 0.916 |
| qtype | number | filters_rewrite | 18 | 1.0 | 0.983 | 1.0 | 0.964 |
| qtype | vague | filters_rewrite | 16 | 1.0 | 0.739 | 1.0 | 0.883 |
| qtype | comparison | filters_v1 | 13 | 0.923 | 0.661 | 1.0 | 0.831 |
| qtype | dated | filters_v1 | 16 | 1.0 | 0.852 | 1.0 | 0.926 |
| qtype | fact | filters_v1 | 20 | 0.95 | 0.757 | 0.95 | 0.911 |
| qtype | number | filters_v1 | 18 | 1.0 | 0.974 | 1.0 | 0.961 |
| qtype | vague | filters_v1 | 16 | 0.875 | 0.61 | 0.938 | 0.82 |
| qtype | comparison | rerank | 13 | 0.692 | 0.346 | 0.923 | 0.693 |
| qtype | dated | rerank | 16 | 1.0 | 0.462 | 1.0 | 0.761 |
| qtype | fact | rerank | 20 | 0.95 | 0.603 | 0.95 | 0.839 |
| qtype | number | rerank | 18 | 0.722 | 0.49 | 0.778 | 0.807 |
| qtype | vague | rerank | 16 | 0.562 | 0.174 | 0.75 | 0.593 |
| qtype | comparison | rrf | 13 | 0.462 | 0.253 | 0.769 | 0.612 |
| qtype | dated | rrf | 16 | 0.75 | 0.335 | 0.812 | 0.715 |
| qtype | fact | rrf | 20 | 0.85 | 0.55 | 0.9 | 0.824 |
| qtype | number | rrf | 18 | 0.444 | 0.402 | 0.611 | 0.748 |
| qtype | vague | rrf | 16 | 0.625 | 0.152 | 0.688 | 0.549 |
| origin | generated | bm25 | 56 | 0.607 | 0.305 | 0.679 | 0.67 |
| origin | hand_verified | bm25 | 27 | 0.63 | 0.452 | 0.889 | 0.703 |
| origin | generated | dense | 56 | 0.518 | 0.283 | 0.571 | 0.692 |
| origin | hand_verified | dense | 27 | 0.556 | 0.254 | 0.778 | 0.643 |
| origin | generated | filters | 56 | 0.982 | 0.854 | 1.0 | 0.922 |
| origin | hand_verified | filters | 27 | 0.963 | 0.697 | 1.0 | 0.858 |
| origin | generated | filters_rewrite | 56 | 1.0 | 0.881 | 1.0 | 0.931 |
| origin | hand_verified | filters_rewrite | 27 | 1.0 | 0.727 | 1.0 | 0.868 |
| origin | generated | filters_v1 | 56 | 0.982 | 0.827 | 0.982 | 0.919 |
| origin | hand_verified | filters_v1 | 27 | 0.889 | 0.68 | 0.963 | 0.844 |
| origin | generated | rerank | 56 | 0.768 | 0.406 | 0.821 | 0.742 |
| origin | hand_verified | rerank | 27 | 0.852 | 0.474 | 1.0 | 0.756 |
| origin | generated | rrf | 56 | 0.625 | 0.325 | 0.696 | 0.705 |
| origin | hand_verified | rrf | 27 | 0.667 | 0.413 | 0.889 | 0.69 |
| bank | ecb | bm25 | 42 | 0.643 | 0.364 | 0.81 | 0.712 |
| bank | fed | bm25 | 41 | 0.585 | 0.342 | 0.683 | 0.649 |
| bank | ecb | dense | 42 | 0.548 | 0.287 | 0.69 | 0.685 |
| bank | fed | dense | 41 | 0.512 | 0.26 | 0.585 | 0.667 |
| bank | ecb | filters | 42 | 0.976 | 0.773 | 1.0 | 0.893 |
| bank | fed | filters | 41 | 0.976 | 0.833 | 1.0 | 0.911 |
| bank | ecb | filters_rewrite | 42 | 1.0 | 0.799 | 1.0 | 0.901 |
| bank | fed | filters_rewrite | 41 | 1.0 | 0.863 | 1.0 | 0.921 |
| bank | ecb | filters_v1 | 42 | 0.952 | 0.766 | 1.0 | 0.892 |
| bank | fed | filters_v1 | 41 | 0.951 | 0.793 | 0.951 | 0.898 |
| bank | ecb | rerank | 42 | 0.905 | 0.445 | 0.929 | 0.765 |
| bank | fed | rerank | 41 | 0.683 | 0.412 | 0.829 | 0.728 |
| bank | ecb | rrf | 42 | 0.762 | 0.41 | 0.881 | 0.738 |
| bank | fed | rrf | 41 | 0.512 | 0.295 | 0.634 | 0.662 |
| copies_source | False | bm25 | 75 | 0.573 | 0.339 | 0.72 | 0.672 |
| copies_source | True | bm25 | 8 | 1.0 | 0.481 | 1.0 | 0.762 |
| copies_source | False | dense | 75 | 0.48 | 0.249 | 0.6 | 0.661 |
| copies_source | True | dense | 8 | 1.0 | 0.504 | 1.0 | 0.814 |
| copies_source | False | filters | 75 | 0.973 | 0.801 | 1.0 | 0.898 |
| copies_source | True | filters | 8 | 1.0 | 0.819 | 1.0 | 0.93 |
| copies_source | False | filters_rewrite | 75 | 1.0 | 0.836 | 1.0 | 0.91 |
| copies_source | True | filters_rewrite | 8 | 1.0 | 0.777 | 1.0 | 0.919 |
| copies_source | False | filters_v1 | 75 | 0.947 | 0.775 | 0.973 | 0.891 |
| copies_source | True | filters_v1 | 8 | 1.0 | 0.819 | 1.0 | 0.93 |
| copies_source | False | rerank | 75 | 0.773 | 0.406 | 0.867 | 0.733 |
| copies_source | True | rerank | 8 | 1.0 | 0.642 | 1.0 | 0.877 |
| copies_source | False | rrf | 75 | 0.6 | 0.323 | 0.733 | 0.685 |
| copies_source | True | rrf | 8 | 1.0 | 0.635 | 1.0 | 0.842 |
