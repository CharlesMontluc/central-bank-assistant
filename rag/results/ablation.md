# Retrieval evaluation: ablation (PRELIMINARY: generated items only, before the hand check is merged)

```json
{
 "run_at": "2026-12-09T14:32:43+00:00",
 "dev": "rag/dev/items.jsonl (provisional)",
 "items": 112,
 "answerable": 84,
 "arms": [
  "dense",
  "bm25",
  "rrf",
  "rerank",
  "filters"
 ],
 "judged_outside_pool": 352,
 "judge_api_calls": 352,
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
| dense | 84 | 0.238 | 0.524 | 0.246 | 0.291 | 0.363 | 0.696 | 0.643 | 0.0 | 0.009 | 0.009 |  |  |  |  | 0.0 |
| bm25 | 84 | 0.417 | 0.607 | 0.305 | 0.368 | 0.493 | 0.701 | 0.726 | 0.143 | 0.006 | 0.008 | dense | +0.083 [-0.048, +0.202] | +0.078 [+0.003, +0.153] | +0.004 [-0.028, +0.038] | 0.0 |
| rrf | 84 | 0.381 | 0.619 | 0.307 | 0.373 | 0.497 | 0.722 | 0.75 | 0.143 | 0.017 | 0.02 | bm25 | +0.012 [-0.083, +0.107] | +0.005 [-0.049, +0.058] | +0.021 [-0.001, +0.043] | 0.0 |
| rerank | 84 | 0.667 | 0.857 | 0.552 | 0.553 | 0.743 | 0.822 | 0.929 | 0.214 | 1.558 | 1.616 | rrf | +0.238 [+0.131, +0.345] | +0.179 [+0.130, +0.232] | +0.100 [+0.078, +0.122] | 0.0 |
| filters | 84 | 0.738 | 0.929 | 0.7 | 0.805 | 0.825 | 0.894 | 0.976 | 0.357 | 1.557 | 1.621 | rerank | +0.071 [+0.000, +0.155] | +0.253 [+0.180, +0.329] | +0.072 [+0.047, +0.098] | 0.419 |

## Every arm against dense

| arm | compared_with | n | Δhit@5 | Δrecall@10 | Δndcg@10 |
|---|---|---|---|---|---|
| bm25 | dense | 84 | +0.083 [-0.048, +0.202] | +0.078 [+0.003, +0.153] | +0.004 [-0.028, +0.038] |
| rrf | dense | 84 | +0.095 [+0.000, +0.190] | +0.083 [+0.026, +0.137] | +0.026 [+0.004, +0.047] |
| rerank | dense | 84 | +0.333 [+0.214, +0.452] | +0.262 [+0.200, +0.326] | +0.126 [+0.101, +0.150] |
| filters | dense | 84 | +0.405 [+0.286, +0.524] | +0.515 [+0.435, +0.589] | +0.197 [+0.169, +0.224] |

## rerank vs rrf per question type

| arm | compared_with | qtype | n | Δhit@5 | Δrecall@10 | Δndcg@10 |
|---|---|---|---|---|---|---|
| rerank | rrf | comparison | 14 | +0.429 [+0.214, +0.714] | +0.126 [+0.033, +0.230] | +0.097 [+0.049, +0.147] |
| rerank | rrf | dated | 16 | +0.250 [+0.062, +0.500] | +0.240 [+0.125, +0.378] | +0.113 [+0.072, +0.160] |
| rerank | rrf | fact | 20 | +0.100 [-0.100, +0.300] | +0.169 [+0.074, +0.283] | +0.066 [+0.040, +0.093] |
| rerank | rrf | number | 18 | +0.444 [+0.222, +0.667] | +0.249 [+0.133, +0.379] | +0.133 [+0.077, +0.185] |
| rerank | rrf | vague | 16 | +0.000 [-0.250, +0.250] | +0.099 [+0.016, +0.191] | +0.094 [+0.038, +0.155] |

## By stratum

| stratum | value | arm | n | hit@5 | recall@10 | ndcg@10 |
|---|---|---|---|---|---|---|
| kind | comparison | bm25 | 14 | 0.5 | 0.335 | 0.67 |
| kind | single | bm25 | 70 | 0.629 | 0.375 | 0.707 |
| kind | comparison | dense | 14 | 0.357 | 0.163 | 0.645 |
| kind | single | dense | 70 | 0.557 | 0.316 | 0.706 |
| kind | comparison | filters | 14 | 0.929 | 0.743 | 0.848 |
| kind | single | filters | 70 | 0.929 | 0.818 | 0.903 |
| kind | comparison | rerank | 14 | 0.857 | 0.418 | 0.765 |
| kind | single | rerank | 70 | 0.857 | 0.579 | 0.833 |
| kind | comparison | rrf | 14 | 0.429 | 0.291 | 0.667 |
| kind | single | rrf | 70 | 0.657 | 0.39 | 0.733 |
| qtype | comparison | bm25 | 14 | 0.5 | 0.335 | 0.67 |
| qtype | dated | bm25 | 16 | 0.625 | 0.369 | 0.713 |
| qtype | fact | bm25 | 20 | 0.8 | 0.467 | 0.782 |
| qtype | number | bm25 | 18 | 0.667 | 0.439 | 0.762 |
| qtype | vague | bm25 | 16 | 0.375 | 0.194 | 0.545 |
| qtype | comparison | dense | 14 | 0.357 | 0.163 | 0.645 |
| qtype | dated | dense | 16 | 0.625 | 0.354 | 0.718 |
| qtype | fact | dense | 20 | 0.85 | 0.466 | 0.762 |
| qtype | number | dense | 18 | 0.333 | 0.284 | 0.721 |
| qtype | vague | dense | 16 | 0.375 | 0.128 | 0.61 |
| qtype | comparison | filters | 14 | 0.929 | 0.743 | 0.848 |
| qtype | dated | filters | 16 | 1.0 | 0.868 | 0.918 |
| qtype | fact | filters | 20 | 0.95 | 0.871 | 0.943 |
| qtype | number | filters | 18 | 1.0 | 1.0 | 0.961 |
| qtype | vague | filters | 16 | 0.75 | 0.495 | 0.772 |
| qtype | comparison | rerank | 14 | 0.857 | 0.418 | 0.765 |
| qtype | dated | rerank | 16 | 1.0 | 0.595 | 0.849 |
| qtype | fact | rerank | 20 | 0.95 | 0.729 | 0.893 |
| qtype | number | rerank | 18 | 0.889 | 0.658 | 0.885 |
| qtype | vague | rerank | 16 | 0.562 | 0.289 | 0.686 |
| qtype | comparison | rrf | 14 | 0.429 | 0.291 | 0.667 |
| qtype | dated | rrf | 16 | 0.75 | 0.355 | 0.736 |
| qtype | fact | rrf | 20 | 0.85 | 0.559 | 0.827 |
| qtype | number | rrf | 18 | 0.444 | 0.409 | 0.751 |
| qtype | vague | rrf | 16 | 0.562 | 0.19 | 0.592 |
| origin | generated | bm25 | 84 | 0.607 | 0.368 | 0.701 |
| origin | generated | dense | 84 | 0.524 | 0.291 | 0.696 |
| origin | generated | filters | 84 | 0.929 | 0.805 | 0.894 |
| origin | generated | rerank | 84 | 0.857 | 0.553 | 0.822 |
| origin | generated | rrf | 84 | 0.619 | 0.373 | 0.722 |
| bank | ecb | bm25 | 43 | 0.628 | 0.378 | 0.728 |
| bank | fed | bm25 | 41 | 0.585 | 0.358 | 0.672 |
| bank | ecb | dense | 43 | 0.535 | 0.309 | 0.704 |
| bank | fed | dense | 41 | 0.512 | 0.271 | 0.688 |
| bank | ecb | filters | 43 | 0.953 | 0.771 | 0.879 |
| bank | fed | filters | 41 | 0.902 | 0.842 | 0.909 |
| bank | ecb | rerank | 43 | 0.884 | 0.564 | 0.827 |
| bank | fed | rerank | 41 | 0.829 | 0.54 | 0.816 |
| bank | ecb | rrf | 43 | 0.744 | 0.432 | 0.754 |
| bank | fed | rrf | 41 | 0.488 | 0.312 | 0.688 |
| copies_source | False | bm25 | 76 | 0.566 | 0.354 | 0.693 |
| copies_source | True | bm25 | 8 | 1.0 | 0.5 | 0.774 |
| copies_source | False | dense | 76 | 0.474 | 0.264 | 0.682 |
| copies_source | True | dense | 8 | 1.0 | 0.542 | 0.829 |
| copies_source | False | filters | 76 | 0.921 | 0.799 | 0.888 |
| copies_source | True | filters | 8 | 1.0 | 0.865 | 0.945 |
| copies_source | False | rerank | 76 | 0.842 | 0.521 | 0.808 |
| copies_source | True | rerank | 8 | 1.0 | 0.856 | 0.949 |
| copies_source | False | rrf | 76 | 0.579 | 0.341 | 0.707 |
| copies_source | True | rrf | 8 | 1.0 | 0.678 | 0.86 |
