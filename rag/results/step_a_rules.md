# Retrieval evaluation: step_a_rules

```json
{
 "run_at": "2026-12-11T10:33:55+00:00",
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
| filters_v1 | 83 | 0.807 | 0.952 | 0.728 | 0.779 | 0.87 | 0.895 | 0.976 | 0.538 | [0.904, 0.988] | [0.720, 0.837] | [0.940, 1.000] | 0.246 | 0.269 |  |  |  |  |  | 0.0 |
| filters_next | 83 | 0.831 | 0.976 | 0.75 | 0.803 | 0.897 | 0.902 | 1.0 | 0.538 | [0.940, 1.000] | [0.750, 0.855] | [1.000, 1.000] | 0.247 | 0.275 | filters_v1 | +0.024 [-0.024, +0.072] | +0.023 [-0.002, +0.056] | +0.024 [+0.000, +0.060] | +0.007 [-0.003, +0.018] | 0.0 |
| filters_both | 83 | 0.831 | 0.976 | 0.75 | 0.803 | 0.897 | 0.902 | 1.0 | 0.538 | [0.940, 1.000] | [0.750, 0.855] | [1.000, 1.000] | 0.25 | 0.284 | filters_v1 | +0.024 [-0.024, +0.072] | +0.023 [-0.002, +0.056] | +0.024 [+0.000, +0.060] | +0.007 [-0.003, +0.018] | 0.0 |

## Every arm against filters_v1

| arm | compared_with | n | Δhit@5 | Δrecall@10 | Δdoc_hit@5 | Δndcg@10 |
|---|---|---|---|---|---|---|
| filters_next | filters_v1 | 83 | +0.024 [-0.024, +0.072] | +0.023 [-0.002, +0.056] | +0.024 [+0.000, +0.060] | +0.007 [-0.003, +0.018] |
| filters_both | filters_v1 | 83 | +0.024 [-0.024, +0.072] | +0.023 [-0.002, +0.056] | +0.024 [+0.000, +0.060] | +0.007 [-0.003, +0.018] |

## By stratum

| stratum | value | arm | n | hit@5 | recall@10 | doc_hit@5 | ndcg@10 |
|---|---|---|---|---|---|---|---|
| kind | comparison | filters_both | 13 | 0.923 | 0.661 | 1.0 | 0.831 |
| kind | single | filters_both | 70 | 0.986 | 0.829 | 1.0 | 0.915 |
| kind | comparison | filters_next | 13 | 0.923 | 0.661 | 1.0 | 0.831 |
| kind | single | filters_next | 70 | 0.986 | 0.829 | 1.0 | 0.915 |
| kind | comparison | filters_v1 | 13 | 0.923 | 0.661 | 1.0 | 0.831 |
| kind | single | filters_v1 | 70 | 0.957 | 0.801 | 0.971 | 0.907 |
| qtype | comparison | filters_both | 13 | 0.923 | 0.661 | 1.0 | 0.831 |
| qtype | dated | filters_both | 16 | 1.0 | 0.852 | 1.0 | 0.92 |
| qtype | fact | filters_both | 20 | 1.0 | 0.793 | 1.0 | 0.914 |
| qtype | number | filters_both | 18 | 1.0 | 0.974 | 1.0 | 0.961 |
| qtype | vague | filters_both | 16 | 0.938 | 0.688 | 1.0 | 0.858 |
| qtype | comparison | filters_next | 13 | 0.923 | 0.661 | 1.0 | 0.831 |
| qtype | dated | filters_next | 16 | 1.0 | 0.852 | 1.0 | 0.92 |
| qtype | fact | filters_next | 20 | 1.0 | 0.793 | 1.0 | 0.914 |
| qtype | number | filters_next | 18 | 1.0 | 0.974 | 1.0 | 0.961 |
| qtype | vague | filters_next | 16 | 0.938 | 0.688 | 1.0 | 0.858 |
| qtype | comparison | filters_v1 | 13 | 0.923 | 0.661 | 1.0 | 0.831 |
| qtype | dated | filters_v1 | 16 | 1.0 | 0.852 | 1.0 | 0.926 |
| qtype | fact | filters_v1 | 20 | 0.95 | 0.757 | 0.95 | 0.911 |
| qtype | number | filters_v1 | 18 | 1.0 | 0.974 | 1.0 | 0.961 |
| qtype | vague | filters_v1 | 16 | 0.875 | 0.61 | 0.938 | 0.82 |
| origin | generated | filters_both | 56 | 0.982 | 0.854 | 1.0 | 0.922 |
| origin | hand_verified | filters_both | 27 | 0.963 | 0.697 | 1.0 | 0.858 |
| origin | generated | filters_next | 56 | 0.982 | 0.854 | 1.0 | 0.922 |
| origin | hand_verified | filters_next | 27 | 0.963 | 0.697 | 1.0 | 0.858 |
| origin | generated | filters_v1 | 56 | 0.982 | 0.827 | 0.982 | 0.919 |
| origin | hand_verified | filters_v1 | 27 | 0.889 | 0.68 | 0.963 | 0.844 |
| bank | ecb | filters_both | 42 | 0.976 | 0.773 | 1.0 | 0.893 |
| bank | fed | filters_both | 41 | 0.976 | 0.833 | 1.0 | 0.911 |
| bank | ecb | filters_next | 42 | 0.976 | 0.773 | 1.0 | 0.893 |
| bank | fed | filters_next | 41 | 0.976 | 0.833 | 1.0 | 0.911 |
| bank | ecb | filters_v1 | 42 | 0.952 | 0.766 | 1.0 | 0.892 |
| bank | fed | filters_v1 | 41 | 0.951 | 0.793 | 0.951 | 0.898 |
| copies_source | False | filters_both | 75 | 0.973 | 0.801 | 1.0 | 0.898 |
| copies_source | True | filters_both | 8 | 1.0 | 0.819 | 1.0 | 0.93 |
| copies_source | False | filters_next | 75 | 0.973 | 0.801 | 1.0 | 0.898 |
| copies_source | True | filters_next | 8 | 1.0 | 0.819 | 1.0 | 0.93 |
| copies_source | False | filters_v1 | 75 | 0.947 | 0.775 | 0.973 | 0.891 |
| copies_source | True | filters_v1 | 8 | 1.0 | 0.819 | 1.0 | 0.93 |
