# Retrieval evaluation: rerank_variants (PRELIMINARY: generated items only, before the hand check is merged)

```json
{
 "run_at": "2026-12-09T13:35:08+00:00",
 "dev": "rag/dev/items.jsonl (provisional)",
 "items": 112,
 "answerable": 84,
 "arms": [
  "rerank",
  "rerank_len512",
  "rerank20"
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
  "RERANK_MODEL": "BAAI/bge-reranker-base",
  "RERANK_N": 30,
  "RERANK_MAX_LENGTH": 256
 }
}
```

| arm | n | hit@1 | hit@5 | recall@5 | recall@10 | mrr@10 | ndcg@10 | doc_hit@5 | both_meetings@5 | p50_s | p95_s | compared_with | Δhit@5 | Δrecall@10 | Δndcg@10 | unjudged_top10_before |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rerank | 84 | 0.667 | 0.857 | 0.571 | 0.593 | 0.743 | 0.845 | 0.929 | 0.214 | 1.732 | 1.92 |  |  |  |  | 0.0 |
| rerank_len512 | 84 | 0.69 | 0.857 | 0.572 | 0.599 | 0.759 | 0.849 | 0.917 | 0.286 | 2.533 | 3.228 | rerank | +0.000 [-0.036, +0.036] | +0.005 [+0.000, +0.014] | +0.004 [+0.001, +0.008] | 0.0 |
| rerank20 | 84 | 0.643 | 0.81 | 0.51 | 0.52 | 0.709 | 0.824 | 0.893 | 0.214 | 1.185 | 1.526 | rerank | -0.048 [-0.107, +0.000] | -0.073 [-0.105, -0.045] | -0.020 [-0.030, -0.012] | 0.0 |

## By stratum

| stratum | value | arm | n | hit@5 | recall@10 | ndcg@10 |
|---|---|---|---|---|---|---|
| kind | comparison | rerank | 14 | 0.857 | 0.475 | 0.8 |
| kind | single | rerank | 70 | 0.857 | 0.617 | 0.854 |
| kind | comparison | rerank20 | 14 | 0.643 | 0.425 | 0.78 |
| kind | single | rerank20 | 70 | 0.843 | 0.539 | 0.833 |
| kind | comparison | rerank_len512 | 14 | 0.857 | 0.493 | 0.817 |
| kind | single | rerank_len512 | 70 | 0.857 | 0.62 | 0.855 |
| qtype | comparison | rerank | 14 | 0.857 | 0.475 | 0.8 |
| qtype | dated | rerank | 16 | 1.0 | 0.657 | 0.875 |
| qtype | fact | rerank | 20 | 0.95 | 0.741 | 0.905 |
| qtype | number | rerank | 18 | 0.889 | 0.706 | 0.9 |
| qtype | vague | rerank | 16 | 0.562 | 0.321 | 0.716 |
| qtype | comparison | rerank20 | 14 | 0.643 | 0.425 | 0.78 |
| qtype | dated | rerank20 | 16 | 1.0 | 0.571 | 0.853 |
| qtype | fact | rerank20 | 20 | 0.95 | 0.709 | 0.898 |
| qtype | number | rerank20 | 18 | 0.778 | 0.545 | 0.858 |
| qtype | vague | rerank20 | 16 | 0.625 | 0.287 | 0.704 |
| qtype | comparison | rerank_len512 | 14 | 0.857 | 0.493 | 0.817 |
| qtype | dated | rerank_len512 | 16 | 0.938 | 0.657 | 0.875 |
| qtype | fact | rerank_len512 | 20 | 0.95 | 0.751 | 0.908 |
| qtype | number | rerank_len512 | 18 | 0.889 | 0.706 | 0.899 |
| qtype | vague | rerank_len512 | 16 | 0.625 | 0.321 | 0.718 |
| origin | generated | rerank | 84 | 0.857 | 0.593 | 0.845 |
| origin | generated | rerank20 | 84 | 0.81 | 0.52 | 0.824 |
| origin | generated | rerank_len512 | 84 | 0.857 | 0.599 | 0.849 |
| bank | ecb | rerank | 43 | 0.884 | 0.604 | 0.847 |
| bank | fed | rerank | 41 | 0.829 | 0.582 | 0.842 |
| bank | ecb | rerank20 | 43 | 0.86 | 0.532 | 0.832 |
| bank | fed | rerank20 | 41 | 0.756 | 0.508 | 0.816 |
| bank | ecb | rerank_len512 | 43 | 0.907 | 0.614 | 0.853 |
| bank | fed | rerank_len512 | 41 | 0.805 | 0.582 | 0.844 |
| copies_source | False | rerank | 76 | 0.842 | 0.561 | 0.832 |
| copies_source | True | rerank | 8 | 1.0 | 0.899 | 0.963 |
| copies_source | False | rerank20 | 76 | 0.789 | 0.495 | 0.813 |
| copies_source | True | rerank20 | 8 | 1.0 | 0.756 | 0.929 |
| copies_source | False | rerank_len512 | 76 | 0.842 | 0.567 | 0.837 |
| copies_source | True | rerank_len512 | 8 | 1.0 | 0.899 | 0.963 |
