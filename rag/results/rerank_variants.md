# Retrieval evaluation: rerank_variants (PRELIMINARY: generated items only, before the hand check is merged)

```json
{
 "run_at": "2026-12-09T14:43:02+00:00",
 "dev": "rag/dev/items.jsonl (provisional)",
 "items": 112,
 "answerable": 84,
 "arms": [
  "rerank",
  "rerank_len512",
  "rerank20",
  "rerank_minilm"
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
| rerank | 84 | 0.667 | 0.857 | 0.552 | 0.553 | 0.743 | 0.822 | 0.929 | 0.214 | 1.587 | 1.73 |  |  |  |  | 0.0 |
| rerank_len512 | 84 | 0.69 | 0.857 | 0.553 | 0.556 | 0.759 | 0.826 | 0.917 | 0.286 | 2.297 | 2.797 | rerank | +0.000 [-0.036, +0.036] | +0.004 [+0.000, +0.009] | +0.004 [+0.001, +0.008] | 0.0 |
| rerank20 | 84 | 0.643 | 0.81 | 0.491 | 0.485 | 0.709 | 0.802 | 0.905 | 0.214 | 1.105 | 1.281 | rerank | -0.048 [-0.107, +0.000] | -0.067 [-0.097, -0.041] | -0.020 [-0.029, -0.011] | 0.0 |
| rerank_minilm | 84 | 0.488 | 0.81 | 0.422 | 0.494 | 0.618 | 0.781 | 0.881 | 0.143 | 0.356 | 0.389 | rerank | -0.048 [-0.107, +0.000] | -0.059 [-0.085, -0.035] | -0.041 [-0.055, -0.026] | 0.0 |

## Every arm against rerank

| arm | compared_with | n | Δhit@5 | Δrecall@10 | Δndcg@10 |
|---|---|---|---|---|---|
| rerank_len512 | rerank | 84 | +0.000 [-0.036, +0.036] | +0.004 [+0.000, +0.009] | +0.004 [+0.001, +0.008] |
| rerank20 | rerank | 84 | -0.048 [-0.107, +0.000] | -0.067 [-0.097, -0.041] | -0.020 [-0.029, -0.011] |
| rerank_minilm | rerank | 84 | -0.048 [-0.107, +0.000] | -0.059 [-0.085, -0.035] | -0.041 [-0.055, -0.026] |

## By stratum

| stratum | value | arm | n | hit@5 | recall@10 | ndcg@10 |
|---|---|---|---|---|---|---|
| kind | comparison | rerank | 14 | 0.857 | 0.418 | 0.765 |
| kind | single | rerank | 70 | 0.857 | 0.579 | 0.833 |
| kind | comparison | rerank20 | 14 | 0.643 | 0.375 | 0.746 |
| kind | single | rerank20 | 70 | 0.843 | 0.507 | 0.813 |
| kind | comparison | rerank_len512 | 14 | 0.857 | 0.43 | 0.782 |
| kind | single | rerank_len512 | 70 | 0.857 | 0.582 | 0.834 |
| kind | comparison | rerank_minilm | 14 | 0.714 | 0.393 | 0.744 |
| kind | single | rerank_minilm | 70 | 0.829 | 0.514 | 0.788 |
| qtype | comparison | rerank | 14 | 0.857 | 0.418 | 0.765 |
| qtype | dated | rerank | 16 | 1.0 | 0.595 | 0.849 |
| qtype | fact | rerank | 20 | 0.95 | 0.729 | 0.893 |
| qtype | number | rerank | 18 | 0.889 | 0.658 | 0.885 |
| qtype | vague | rerank | 16 | 0.562 | 0.289 | 0.686 |
| qtype | comparison | rerank20 | 14 | 0.643 | 0.375 | 0.746 |
| qtype | dated | rerank20 | 16 | 1.0 | 0.519 | 0.827 |
| qtype | fact | rerank20 | 20 | 0.95 | 0.697 | 0.886 |
| qtype | number | rerank20 | 18 | 0.778 | 0.508 | 0.844 |
| qtype | vague | rerank20 | 16 | 0.625 | 0.257 | 0.674 |
| qtype | comparison | rerank_len512 | 14 | 0.857 | 0.43 | 0.782 |
| qtype | dated | rerank_len512 | 16 | 0.938 | 0.595 | 0.849 |
| qtype | fact | rerank_len512 | 20 | 0.95 | 0.736 | 0.895 |
| qtype | number | rerank_len512 | 18 | 0.889 | 0.658 | 0.884 |
| qtype | vague | rerank_len512 | 16 | 0.625 | 0.289 | 0.688 |
| qtype | comparison | rerank_minilm | 14 | 0.714 | 0.393 | 0.744 |
| qtype | dated | rerank_minilm | 16 | 1.0 | 0.518 | 0.796 |
| qtype | fact | rerank_minilm | 20 | 0.95 | 0.629 | 0.839 |
| qtype | number | rerank_minilm | 18 | 0.778 | 0.619 | 0.829 |
| qtype | vague | rerank_minilm | 16 | 0.562 | 0.247 | 0.672 |
| origin | generated | rerank | 84 | 0.857 | 0.553 | 0.822 |
| origin | generated | rerank20 | 84 | 0.81 | 0.485 | 0.802 |
| origin | generated | rerank_len512 | 84 | 0.857 | 0.556 | 0.826 |
| origin | generated | rerank_minilm | 84 | 0.81 | 0.494 | 0.781 |
| bank | ecb | rerank | 43 | 0.884 | 0.564 | 0.827 |
| bank | fed | rerank | 41 | 0.829 | 0.54 | 0.816 |
| bank | ecb | rerank20 | 43 | 0.86 | 0.499 | 0.813 |
| bank | fed | rerank20 | 41 | 0.756 | 0.471 | 0.791 |
| bank | ecb | rerank_len512 | 43 | 0.907 | 0.571 | 0.833 |
| bank | fed | rerank_len512 | 41 | 0.805 | 0.54 | 0.818 |
| bank | ecb | rerank_minilm | 43 | 0.907 | 0.498 | 0.786 |
| bank | fed | rerank_minilm | 41 | 0.707 | 0.489 | 0.776 |
| copies_source | False | rerank | 76 | 0.842 | 0.521 | 0.808 |
| copies_source | True | rerank | 8 | 1.0 | 0.856 | 0.949 |
| copies_source | False | rerank20 | 76 | 0.789 | 0.461 | 0.79 |
| copies_source | True | rerank20 | 8 | 1.0 | 0.719 | 0.916 |
| copies_source | False | rerank_len512 | 76 | 0.842 | 0.525 | 0.813 |
| copies_source | True | rerank_len512 | 8 | 1.0 | 0.856 | 0.95 |
| copies_source | False | rerank_minilm | 76 | 0.789 | 0.464 | 0.768 |
| copies_source | True | rerank_minilm | 8 | 1.0 | 0.779 | 0.901 |
