# Retrieval evaluation: rewrite (PRELIMINARY: generated items only, before the hand check is merged)

```json
{
 "run_at": "2026-12-09T15:04:11+00:00",
 "dev": "rag/dev/items.jsonl (provisional)",
 "items": 112,
 "answerable": 84,
 "arms": [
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
  "RERANK_MODEL": "BAAI/bge-reranker-base",
  "RERANK_N": 30,
  "RERANK_MAX_LENGTH": 256
 }
}
```

| arm | n | hit@1 | hit@5 | recall@5 | recall@10 | mrr@10 | ndcg@10 | doc_hit@5 | both_meetings@5 | p50_s | p95_s | compared_with | Δhit@5 | Δrecall@10 | Δndcg@10 | unjudged_top10_before |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| filters | 84 | 0.738 | 0.929 | 0.699 | 0.799 | 0.825 | 0.89 | 0.988 | 0.357 | 1.579 | 1.644 |  |  |  |  | 0.0 |
| filters_rewrite | 84 | 0.738 | 0.976 | 0.718 | 0.818 | 0.841 | 0.898 | 0.988 | 0.429 | 2.547 | 3.742 | filters | +0.048 [+0.012, +0.095] | +0.020 [-0.002, +0.044] | +0.008 [+0.000, +0.017] | 0.114 |

## By stratum

| stratum | value | arm | n | hit@5 | recall@10 | ndcg@10 |
|---|---|---|---|---|---|---|
| kind | comparison | filters | 14 | 0.929 | 0.731 | 0.844 |
| kind | single | filters | 70 | 0.929 | 0.812 | 0.9 |
| kind | comparison | filters_rewrite | 14 | 1.0 | 0.76 | 0.85 |
| kind | single | filters_rewrite | 70 | 0.971 | 0.83 | 0.908 |
| qtype | comparison | filters | 14 | 0.929 | 0.731 | 0.844 |
| qtype | dated | filters | 16 | 1.0 | 0.862 | 0.915 |
| qtype | fact | filters | 20 | 0.95 | 0.871 | 0.945 |
| qtype | number | filters | 18 | 1.0 | 1.0 | 0.961 |
| qtype | vague | filters | 16 | 0.75 | 0.478 | 0.758 |
| qtype | comparison | filters_rewrite | 14 | 1.0 | 0.76 | 0.85 |
| qtype | dated | filters_rewrite | 16 | 1.0 | 0.874 | 0.915 |
| qtype | fact | filters_rewrite | 20 | 0.95 | 0.854 | 0.945 |
| qtype | number | filters_rewrite | 18 | 1.0 | 1.0 | 0.961 |
| qtype | vague | filters_rewrite | 16 | 0.938 | 0.565 | 0.793 |
| origin | generated | filters | 84 | 0.929 | 0.799 | 0.89 |
| origin | generated | filters_rewrite | 84 | 0.976 | 0.818 | 0.898 |
| bank | ecb | filters | 43 | 0.953 | 0.762 | 0.874 |
| bank | fed | filters | 41 | 0.902 | 0.837 | 0.907 |
| bank | ecb | filters_rewrite | 43 | 1.0 | 0.794 | 0.886 |
| bank | fed | filters_rewrite | 41 | 0.951 | 0.844 | 0.911 |
| copies_source | False | filters | 76 | 0.921 | 0.792 | 0.885 |
| copies_source | True | filters | 8 | 1.0 | 0.865 | 0.945 |
| copies_source | False | filters_rewrite | 76 | 0.974 | 0.814 | 0.893 |
| copies_source | True | filters_rewrite | 8 | 1.0 | 0.865 | 0.947 |
