# Retrieval evaluation: query_understanding (PRELIMINARY: generated items only, before the hand check is merged)

```json
{
 "run_at": "2026-12-09T15:15:53+00:00",
 "dev": "rag/dev/items.jsonl (provisional)",
 "items": 112,
 "answerable": 84,
 "arms": [
  "filters_noperiods",
  "filters",
  "filters_rewrite"
 ],
 "judged_outside_pool": 80,
 "judge_api_calls": 80,
 "config": {
  "EMBED_MODEL": "BAAI/bge-small-en-v1.5",
  "EMBED_QUERY_PREFIX": "Represent this sentence for searching relevant passages: ",
  "EVAL_THREADS": 2,
  "EVAL_CANDIDATES": 20,
  "POOL_K": 10,
  "POOL_MEETING_K": 5,
  "RRF_K": 60,
  "HYBRID_CANDIDATES": 50,
  "RERANK_MODEL": "BAAI/bge-reranker-base",
  "RERANK_N": 30,
  "RERANK_MAX_LENGTH": 256
 }
}
```

| arm | n | hit@1 | hit@5 | recall@5 | recall@10 | mrr@10 | ndcg@10 | doc_hit@5 | both_meetings@5 | p50_s | p95_s | compared_with | Δhit@5 | Δrecall@10 | Δndcg@10 | unjudged_top10_before |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| filters_noperiods | 84 | 0.738 | 0.929 | 0.699 | 0.791 | 0.825 | 0.885 | 0.988 | 0.357 | 1.551 | 1.662 |  |  |  |  | 0.0 |
| filters | 84 | 0.774 | 0.952 | 0.744 | 0.822 | 0.851 | 0.902 | 0.964 | 0.357 | 1.583 | 1.677 | filters_noperiods | +0.024 [-0.036, +0.083] | +0.030 [-0.007, +0.068] | +0.017 [-0.001, +0.035] | 0.076 |
| filters_rewrite | 84 | 0.786 | 0.964 | 0.754 | 0.833 | 0.865 | 0.909 | 0.964 | 0.429 | 1.724 | 2.155 | filters | +0.012 [+0.000, +0.036] | +0.011 [-0.004, +0.029] | +0.006 [+0.000, +0.014] | 0.081 |

## Every arm against filters_noperiods

| arm | compared_with | n | Δhit@5 | Δrecall@10 | Δndcg@10 |
|---|---|---|---|---|---|
| filters | filters_noperiods | 84 | +0.024 [-0.036, +0.083] | +0.030 [-0.007, +0.068] | +0.017 [-0.001, +0.035] |
| filters_rewrite | filters_noperiods | 84 | +0.036 [-0.024, +0.095] | +0.042 [-0.000, +0.085] | +0.023 [+0.003, +0.044] |

## By stratum

| stratum | value | arm | n | hit@5 | recall@10 | ndcg@10 |
|---|---|---|---|---|---|---|
| kind | comparison | filters | 14 | 0.929 | 0.731 | 0.844 |
| kind | single | filters | 70 | 0.957 | 0.84 | 0.914 |
| kind | comparison | filters_noperiods | 14 | 0.929 | 0.731 | 0.844 |
| kind | single | filters_noperiods | 70 | 0.929 | 0.803 | 0.894 |
| kind | comparison | filters_rewrite | 14 | 1.0 | 0.76 | 0.85 |
| kind | single | filters_rewrite | 70 | 0.957 | 0.848 | 0.92 |
| qtype | comparison | filters | 14 | 0.929 | 0.731 | 0.844 |
| qtype | dated | filters | 16 | 1.0 | 0.862 | 0.915 |
| qtype | fact | filters | 20 | 0.95 | 0.871 | 0.945 |
| qtype | number | filters | 18 | 1.0 | 1.0 | 0.961 |
| qtype | vague | filters | 16 | 0.875 | 0.598 | 0.819 |
| qtype | comparison | filters_noperiods | 14 | 0.929 | 0.731 | 0.844 |
| qtype | dated | filters_noperiods | 16 | 1.0 | 0.862 | 0.915 |
| qtype | fact | filters_noperiods | 20 | 0.95 | 0.871 | 0.945 |
| qtype | number | filters_noperiods | 18 | 1.0 | 1.0 | 0.961 |
| qtype | vague | filters_noperiods | 16 | 0.75 | 0.439 | 0.731 |
| qtype | comparison | filters_rewrite | 14 | 1.0 | 0.76 | 0.85 |
| qtype | dated | filters_rewrite | 16 | 1.0 | 0.874 | 0.915 |
| qtype | fact | filters_rewrite | 20 | 0.95 | 0.854 | 0.945 |
| qtype | number | filters_rewrite | 18 | 1.0 | 1.0 | 0.961 |
| qtype | vague | filters_rewrite | 16 | 0.875 | 0.642 | 0.848 |
| origin | generated | filters | 84 | 0.952 | 0.822 | 0.902 |
| origin | generated | filters_noperiods | 84 | 0.929 | 0.791 | 0.885 |
| origin | generated | filters_rewrite | 84 | 0.964 | 0.833 | 0.909 |
| bank | ecb | filters | 43 | 0.953 | 0.8 | 0.893 |
| bank | fed | filters | 41 | 0.951 | 0.845 | 0.911 |
| bank | ecb | filters_noperiods | 43 | 0.953 | 0.757 | 0.87 |
| bank | fed | filters_noperiods | 41 | 0.902 | 0.828 | 0.901 |
| bank | ecb | filters_rewrite | 43 | 0.977 | 0.813 | 0.901 |
| bank | fed | filters_rewrite | 41 | 0.951 | 0.854 | 0.917 |
| copies_source | False | filters | 76 | 0.947 | 0.817 | 0.898 |
| copies_source | True | filters | 8 | 1.0 | 0.865 | 0.945 |
| copies_source | False | filters_noperiods | 76 | 0.921 | 0.784 | 0.879 |
| copies_source | True | filters_noperiods | 8 | 1.0 | 0.865 | 0.945 |
| copies_source | False | filters_rewrite | 76 | 0.961 | 0.83 | 0.904 |
| copies_source | True | filters_rewrite | 8 | 1.0 | 0.865 | 0.947 |
