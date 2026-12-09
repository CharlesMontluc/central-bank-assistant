# Retrieval evaluation: ablation (PRELIMINARY: generated items only, before the hand check is merged)

```json
{
 "run_at": "2026-12-09T13:24:35+00:00",
 "dev": "rag/dev/items.jsonl (provisional)",
 "items": 112,
 "answerable": 84,
 "arms": [
  "dense",
  "bm25",
  "rrf",
  "rerank"
 ],
 "judged_outside_pool": 100,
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
| dense | 84 | 0.238 | 0.524 | 0.249 | 0.311 | 0.363 | 0.716 | 0.631 | 0.0 | 0.008 | 0.008 |  |  |  |  | 0.0 |
| bm25 | 84 | 0.417 | 0.607 | 0.315 | 0.391 | 0.493 | 0.72 | 0.69 | 0.143 | 0.006 | 0.008 | dense | +0.083 [-0.048, +0.202] | +0.079 [+0.000, +0.161] | +0.003 [-0.030, +0.038] | 0.0 |
| rrf | 84 | 0.381 | 0.619 | 0.314 | 0.401 | 0.497 | 0.742 | 0.75 | 0.143 | 0.016 | 0.018 | bm25 | +0.012 [-0.083, +0.107] | +0.011 [-0.047, +0.067] | +0.022 [-0.000, +0.045] | 0.119 |
| rerank | 84 | 0.667 | 0.857 | 0.571 | 0.593 | 0.743 | 0.845 | 0.929 | 0.214 | 1.665 | 1.925 | rrf | +0.238 [+0.131, +0.345] | +0.192 [+0.140, +0.248] | +0.103 [+0.081, +0.125] | 0.0 |

## By stratum

| stratum | value | arm | n | hit@5 | recall@10 | ndcg@10 |
|---|---|---|---|---|---|---|
| kind | comparison | bm25 | 14 | 0.5 | 0.38 | 0.701 |
| kind | single | bm25 | 70 | 0.629 | 0.393 | 0.724 |
| kind | comparison | dense | 14 | 0.357 | 0.183 | 0.676 |
| kind | single | dense | 70 | 0.557 | 0.337 | 0.725 |
| kind | comparison | rerank | 14 | 0.857 | 0.475 | 0.8 |
| kind | single | rerank | 70 | 0.857 | 0.617 | 0.854 |
| kind | comparison | rrf | 14 | 0.429 | 0.336 | 0.7 |
| kind | single | rrf | 70 | 0.657 | 0.415 | 0.75 |
| qtype | comparison | bm25 | 14 | 0.5 | 0.38 | 0.701 |
| qtype | dated | bm25 | 16 | 0.625 | 0.392 | 0.735 |
| qtype | fact | bm25 | 20 | 0.8 | 0.48 | 0.795 |
| qtype | number | bm25 | 18 | 0.667 | 0.457 | 0.773 |
| qtype | vague | bm25 | 16 | 0.375 | 0.212 | 0.569 |
| qtype | comparison | dense | 14 | 0.357 | 0.183 | 0.676 |
| qtype | dated | dense | 16 | 0.625 | 0.395 | 0.742 |
| qtype | fact | dense | 20 | 0.85 | 0.485 | 0.774 |
| qtype | number | dense | 18 | 0.333 | 0.298 | 0.732 |
| qtype | vague | dense | 16 | 0.375 | 0.138 | 0.637 |
| qtype | comparison | rerank | 14 | 0.857 | 0.475 | 0.8 |
| qtype | dated | rerank | 16 | 1.0 | 0.657 | 0.875 |
| qtype | fact | rerank | 20 | 0.95 | 0.741 | 0.905 |
| qtype | number | rerank | 18 | 0.889 | 0.706 | 0.9 |
| qtype | vague | rerank | 16 | 0.562 | 0.321 | 0.716 |
| qtype | comparison | rrf | 14 | 0.429 | 0.336 | 0.7 |
| qtype | dated | rrf | 16 | 0.75 | 0.388 | 0.759 |
| qtype | fact | rrf | 20 | 0.85 | 0.578 | 0.839 |
| qtype | number | rrf | 18 | 0.444 | 0.435 | 0.763 |
| qtype | vague | rrf | 16 | 0.562 | 0.214 | 0.617 |
| origin | generated | bm25 | 84 | 0.607 | 0.391 | 0.72 |
| origin | generated | dense | 84 | 0.524 | 0.311 | 0.716 |
| origin | generated | rerank | 84 | 0.857 | 0.593 | 0.845 |
| origin | generated | rrf | 84 | 0.619 | 0.401 | 0.742 |
| bank | ecb | bm25 | 43 | 0.628 | 0.399 | 0.746 |
| bank | fed | bm25 | 41 | 0.585 | 0.382 | 0.693 |
| bank | ecb | dense | 43 | 0.535 | 0.327 | 0.721 |
| bank | fed | dense | 41 | 0.512 | 0.295 | 0.711 |
| bank | ecb | rerank | 43 | 0.884 | 0.604 | 0.847 |
| bank | fed | rerank | 41 | 0.829 | 0.582 | 0.842 |
| bank | ecb | rrf | 43 | 0.744 | 0.456 | 0.772 |
| bank | fed | rrf | 41 | 0.488 | 0.344 | 0.711 |
| copies_source | False | bm25 | 76 | 0.566 | 0.377 | 0.713 |
| copies_source | True | bm25 | 8 | 1.0 | 0.519 | 0.785 |
| copies_source | False | dense | 76 | 0.474 | 0.284 | 0.703 |
| copies_source | True | dense | 8 | 1.0 | 0.569 | 0.84 |
| copies_source | False | rerank | 76 | 0.842 | 0.561 | 0.832 |
| copies_source | True | rerank | 8 | 1.0 | 0.899 | 0.963 |
| copies_source | False | rrf | 76 | 0.579 | 0.369 | 0.728 |
| copies_source | True | rrf | 8 | 1.0 | 0.712 | 0.872 |
