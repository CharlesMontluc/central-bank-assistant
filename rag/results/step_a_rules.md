# Retrieval evaluation: step_a_rules

```json
{
 "run_at": "2026-12-12T14:22:40+00:00",
 "dev": "rag/dev_questions.jsonl",
 "items": 109,
 "answerable": 83,
 "arms": [
  "filters_v1",
  "filters_next",
  "filters_both"
 ],
 "judged_outside_pool": 0,
 "judge_api_calls": 0,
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
| filters_v1 | 83 | 0.807 | 0.952 | 0.725 | 0.772 | 0.87 | 0.894 | 0.976 | 0.538 | [0.904, 0.988] | [0.711, 0.830] | [0.940, 1.000] | 0.247 | 0.282 |  |  |  |  |  | 0.0 |
| filters_next | 83 | 0.831 | 0.976 | 0.747 | 0.797 | 0.897 | 0.901 | 1.0 | 0.538 | [0.940, 1.000] | [0.743, 0.849] | [1.000, 1.000] | 0.254 | 0.285 | filters_v1 | +0.024 [-0.024, +0.072] | +0.025 [+0.000, +0.057] | +0.024 [+0.000, +0.060] | +0.008 [-0.002, +0.019] | 0.0 |
| filters_both | 83 | 0.831 | 0.976 | 0.747 | 0.797 | 0.897 | 0.901 | 1.0 | 0.538 | [0.940, 1.000] | [0.743, 0.849] | [1.000, 1.000] | 0.252 | 0.279 | filters_v1 | +0.024 [-0.024, +0.072] | +0.025 [+0.000, +0.057] | +0.024 [+0.000, +0.060] | +0.008 [-0.002, +0.019] | 0.0 |

## Every arm against filters_v1

| arm | compared_with | n | Δhit@5 | Δrecall@10 | Δdoc_hit@5 | Δndcg@10 |
|---|---|---|---|---|---|---|
| filters_next | filters_v1 | 83 | +0.024 [-0.024, +0.072] | +0.025 [+0.000, +0.057] | +0.024 [+0.000, +0.060] | +0.008 [-0.002, +0.019] |
| filters_both | filters_v1 | 83 | +0.024 [-0.024, +0.072] | +0.025 [+0.000, +0.057] | +0.024 [+0.000, +0.060] | +0.008 [-0.002, +0.019] |

## By stratum

| stratum | value | arm | n | hit@5 | recall@10 | doc_hit@5 | ndcg@10 |
|---|---|---|---|---|---|---|---|
| kind | comparison | filters_both | 13 | 0.923 | 0.618 | 1.0 | 0.817 |
| kind | single | filters_both | 70 | 0.986 | 0.83 | 1.0 | 0.917 |
| kind | comparison | filters_next | 13 | 0.923 | 0.618 | 1.0 | 0.817 |
| kind | single | filters_next | 70 | 0.986 | 0.83 | 1.0 | 0.917 |
| kind | comparison | filters_v1 | 13 | 0.923 | 0.618 | 1.0 | 0.817 |
| kind | single | filters_v1 | 70 | 0.957 | 0.801 | 0.971 | 0.908 |
| qtype | comparison | filters_both | 13 | 0.923 | 0.618 | 1.0 | 0.817 |
| qtype | dated | filters_both | 16 | 1.0 | 0.852 | 1.0 | 0.92 |
| qtype | fact | filters_both | 20 | 1.0 | 0.793 | 1.0 | 0.918 |
| qtype | number | filters_both | 18 | 1.0 | 0.974 | 1.0 | 0.961 |
| qtype | vague | filters_both | 16 | 0.938 | 0.694 | 1.0 | 0.862 |
| qtype | comparison | filters_next | 13 | 0.923 | 0.618 | 1.0 | 0.817 |
| qtype | dated | filters_next | 16 | 1.0 | 0.852 | 1.0 | 0.92 |
| qtype | fact | filters_next | 20 | 1.0 | 0.793 | 1.0 | 0.918 |
| qtype | number | filters_next | 18 | 1.0 | 0.974 | 1.0 | 0.961 |
| qtype | vague | filters_next | 16 | 0.938 | 0.694 | 1.0 | 0.862 |
| qtype | comparison | filters_v1 | 13 | 0.923 | 0.618 | 1.0 | 0.817 |
| qtype | dated | filters_v1 | 16 | 1.0 | 0.852 | 1.0 | 0.926 |
| qtype | fact | filters_v1 | 20 | 0.95 | 0.757 | 0.95 | 0.915 |
| qtype | number | filters_v1 | 18 | 1.0 | 0.974 | 1.0 | 0.961 |
| qtype | vague | filters_v1 | 16 | 0.875 | 0.61 | 0.938 | 0.82 |
| origin | generated | filters_both | 56 | 0.982 | 0.856 | 1.0 | 0.924 |
| origin | hand_verified | filters_both | 27 | 0.963 | 0.676 | 1.0 | 0.854 |
| origin | generated | filters_next | 56 | 0.982 | 0.856 | 1.0 | 0.924 |
| origin | hand_verified | filters_next | 27 | 0.963 | 0.676 | 1.0 | 0.854 |
| origin | generated | filters_v1 | 56 | 0.982 | 0.827 | 0.982 | 0.919 |
| origin | hand_verified | filters_v1 | 27 | 0.889 | 0.659 | 0.963 | 0.84 |
| bank | ecb | filters_both | 42 | 0.976 | 0.764 | 1.0 | 0.891 |
| bank | fed | filters_both | 41 | 0.976 | 0.831 | 1.0 | 0.912 |
| bank | ecb | filters_next | 42 | 0.976 | 0.764 | 1.0 | 0.891 |
| bank | fed | filters_next | 41 | 0.976 | 0.831 | 1.0 | 0.912 |
| bank | ecb | filters_v1 | 42 | 0.952 | 0.754 | 1.0 | 0.889 |
| bank | fed | filters_v1 | 41 | 0.951 | 0.791 | 0.951 | 0.899 |
| copies_source | False | filters_both | 75 | 0.973 | 0.795 | 1.0 | 0.897 |
| copies_source | True | filters_both | 8 | 1.0 | 0.819 | 1.0 | 0.939 |
| copies_source | False | filters_next | 75 | 0.973 | 0.795 | 1.0 | 0.897 |
| copies_source | True | filters_next | 8 | 1.0 | 0.819 | 1.0 | 0.939 |
| copies_source | False | filters_v1 | 75 | 0.947 | 0.767 | 0.973 | 0.889 |
| copies_source | True | filters_v1 | 8 | 1.0 | 0.819 | 1.0 | 0.939 |
