# Retrieval evaluation: step_a_rules (PRELIMINARY: generated items only, before the hand check is merged)

```json
{
 "run_at": "2026-12-09T16:54:13+00:00",
 "dev": "rag/dev/items.jsonl (provisional)",
 "items": 110,
 "answerable": 84,
 "arms": [
  "filters_v1",
  "filters_next",
  "filters_both"
 ],
 "judged_outside_pool": 18,
 "judge_api_calls": 18,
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
| filters_v1 | 84 | 0.798 | 0.94 | 0.736 | 0.778 | 0.863 | 0.897 | 0.976 | 0.429 | [0.881, 0.988] | [0.716, 0.837] | [0.940, 1.000] | 0.258 | 0.291 |  |  |  |  |  | 0.0 |
| filters_next | 84 | 0.821 | 0.964 | 0.759 | 0.807 | 0.889 | 0.906 | 1.0 | 0.429 | [0.917, 1.000] | [0.753, 0.859] | [1.000, 1.000] | 0.256 | 0.281 | filters_v1 | +0.024 [-0.024, +0.071] | +0.029 [+0.004, +0.061] | +0.024 [+0.000, +0.060] | +0.009 [-0.001, +0.020] | 0.021 |
| filters_both | 84 | 0.821 | 0.964 | 0.759 | 0.807 | 0.889 | 0.906 | 1.0 | 0.429 | [0.917, 1.000] | [0.753, 0.859] | [1.000, 1.000] | 0.256 | 0.284 | filters_v1 | +0.024 [-0.024, +0.071] | +0.029 [+0.004, +0.061] | +0.024 [+0.000, +0.060] | +0.009 [-0.001, +0.020] | 0.021 |

## Every arm against filters_v1

| arm | compared_with | n | Δhit@5 | Δrecall@10 | Δdoc_hit@5 | Δndcg@10 |
|---|---|---|---|---|---|---|
| filters_next | filters_v1 | 84 | +0.024 [-0.024, +0.071] | +0.029 [+0.004, +0.061] | +0.024 [+0.000, +0.060] | +0.009 [-0.001, +0.020] |
| filters_both | filters_v1 | 84 | +0.024 [-0.024, +0.071] | +0.029 [+0.004, +0.061] | +0.024 [+0.000, +0.060] | +0.009 [-0.001, +0.020] |

## By stratum

| stratum | value | arm | n | hit@5 | recall@10 | doc_hit@5 | ndcg@10 |
|---|---|---|---|---|---|---|---|
| kind | comparison | filters_both | 14 | 0.857 | 0.568 | 1.0 | 0.808 |
| kind | single | filters_both | 70 | 0.986 | 0.854 | 1.0 | 0.925 |
| kind | comparison | filters_next | 14 | 0.857 | 0.568 | 1.0 | 0.808 |
| kind | single | filters_next | 70 | 0.986 | 0.854 | 1.0 | 0.925 |
| kind | comparison | filters_v1 | 14 | 0.857 | 0.568 | 1.0 | 0.808 |
| kind | single | filters_v1 | 70 | 0.957 | 0.82 | 0.971 | 0.915 |
| qtype | comparison | filters_both | 14 | 0.857 | 0.568 | 1.0 | 0.808 |
| qtype | dated | filters_both | 16 | 1.0 | 0.852 | 1.0 | 0.92 |
| qtype | fact | filters_both | 20 | 1.0 | 0.879 | 1.0 | 0.949 |
| qtype | number | filters_both | 18 | 1.0 | 0.974 | 1.0 | 0.961 |
| qtype | vague | filters_both | 16 | 0.938 | 0.692 | 1.0 | 0.859 |
| qtype | comparison | filters_next | 14 | 0.857 | 0.568 | 1.0 | 0.808 |
| qtype | dated | filters_next | 16 | 1.0 | 0.852 | 1.0 | 0.92 |
| qtype | fact | filters_next | 20 | 1.0 | 0.879 | 1.0 | 0.949 |
| qtype | number | filters_next | 18 | 1.0 | 0.974 | 1.0 | 0.961 |
| qtype | vague | filters_next | 16 | 0.938 | 0.692 | 1.0 | 0.859 |
| qtype | comparison | filters_v1 | 14 | 0.857 | 0.568 | 1.0 | 0.808 |
| qtype | dated | filters_v1 | 16 | 1.0 | 0.852 | 1.0 | 0.926 |
| qtype | fact | filters_v1 | 20 | 0.95 | 0.829 | 0.95 | 0.94 |
| qtype | number | filters_v1 | 18 | 1.0 | 0.974 | 1.0 | 0.961 |
| qtype | vague | filters_v1 | 16 | 0.875 | 0.604 | 0.938 | 0.819 |
| origin | generated | filters_both | 84 | 0.964 | 0.807 | 1.0 | 0.906 |
| origin | generated | filters_next | 84 | 0.964 | 0.807 | 1.0 | 0.906 |
| origin | generated | filters_v1 | 84 | 0.94 | 0.778 | 0.976 | 0.897 |
| bank | ecb | filters_both | 43 | 0.953 | 0.768 | 1.0 | 0.892 |
| bank | fed | filters_both | 41 | 0.976 | 0.847 | 1.0 | 0.92 |
| bank | ecb | filters_next | 43 | 0.953 | 0.768 | 1.0 | 0.892 |
| bank | fed | filters_next | 41 | 0.976 | 0.847 | 1.0 | 0.92 |
| bank | ecb | filters_v1 | 43 | 0.93 | 0.752 | 1.0 | 0.888 |
| bank | fed | filters_v1 | 41 | 0.951 | 0.806 | 0.951 | 0.906 |
| copies_source | False | filters_both | 76 | 0.961 | 0.795 | 1.0 | 0.898 |
| copies_source | True | filters_both | 8 | 1.0 | 0.914 | 1.0 | 0.974 |
| copies_source | False | filters_next | 76 | 0.961 | 0.795 | 1.0 | 0.898 |
| copies_source | True | filters_next | 8 | 1.0 | 0.914 | 1.0 | 0.974 |
| copies_source | False | filters_v1 | 76 | 0.934 | 0.764 | 0.974 | 0.889 |
| copies_source | True | filters_v1 | 8 | 1.0 | 0.914 | 1.0 | 0.974 |
