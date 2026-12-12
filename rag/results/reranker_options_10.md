# Retrieval evaluation: reranker_options_10 (PRELIMINARY: generated items only, before the hand check is merged)

```json
{
 "run_at": "2026-12-09T15:47:07+00:00",
 "dev": "rag/dev/items.jsonl (provisional)",
 "items": 112,
 "answerable": 84,
 "arms": [
  "filters",
  "minilm10_256",
  "minilm10_128"
 ],
 "judged_outside_pool": 1,
 "judge_api_calls": 1,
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

| arm | n | hit@1 | hit@5 | recall@5 | recall@10 | mrr@10 | ndcg@10 | doc_hit@5 | both_meetings@5 | hit@5 95% CI | recall@10 95% CI | doc_hit@5 95% CI | p50_s | p95_s | compared_with | Δhit@5 | Δrecall@10 | Δdoc_hit@5 | Δndcg@10 | unjudged_top10_before |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| filters | 84 | 0.774 | 0.952 | 0.736 | 0.775 | 0.851 | 0.889 | 0.964 | 0.357 | [0.905, 0.988] | [0.717, 0.830] | [0.917, 1.000] | 1.575 | 1.669 |  |  |  |  |  | 0.0 |
| minilm10_256 | 84 | 0.786 | 0.952 | 0.717 | 0.714 | 0.849 | 0.879 | 0.976 | 0.429 | [0.905, 0.988] | [0.648, 0.779] | [0.940, 1.000] | 0.133 | 0.156 | filters | +0.000 [-0.048, +0.048] | -0.061 [-0.104, -0.022] | +0.012 [+0.000, +0.036] | -0.010 [-0.026, +0.005] | 0.001 |
| minilm10_128 | 84 | 0.714 | 0.905 | 0.679 | 0.714 | 0.796 | 0.87 | 0.964 | 0.571 | [0.833, 0.964] | [0.648, 0.779] | [0.917, 1.000] | 0.071 | 0.095 | filters | -0.048 [-0.107, +0.000] | -0.061 [-0.104, -0.022] | +0.000 [+0.000, +0.000] | -0.019 [-0.036, -0.003] | 0.001 |

## Every arm against filters

| arm | compared_with | n | Δhit@5 | Δrecall@10 | Δdoc_hit@5 | Δndcg@10 |
|---|---|---|---|---|---|---|
| minilm10_256 | filters | 84 | +0.000 [-0.048, +0.048] | -0.061 [-0.104, -0.022] | +0.012 [+0.000, +0.036] | -0.010 [-0.026, +0.005] |
| minilm10_128 | filters | 84 | -0.048 [-0.107, +0.000] | -0.061 [-0.104, -0.022] | +0.000 [+0.000, +0.000] | -0.019 [-0.036, -0.003] |

## By stratum

| stratum | value | arm | n | hit@5 | recall@10 | doc_hit@5 | ndcg@10 |
|---|---|---|---|---|---|---|---|
| kind | comparison | filters | 14 | 0.929 | 0.604 | 1.0 | 0.805 |
| kind | single | filters | 70 | 0.957 | 0.809 | 0.957 | 0.906 |
| kind | comparison | minilm10_128 | 14 | 0.929 | 0.521 | 1.0 | 0.796 |
| kind | single | minilm10_128 | 70 | 0.9 | 0.753 | 0.957 | 0.885 |
| kind | comparison | minilm10_256 | 14 | 0.929 | 0.521 | 1.0 | 0.799 |
| kind | single | minilm10_256 | 70 | 0.957 | 0.753 | 0.971 | 0.895 |
| qtype | comparison | filters | 14 | 0.929 | 0.604 | 1.0 | 0.805 |
| qtype | dated | filters | 16 | 1.0 | 0.782 | 1.0 | 0.894 |
| qtype | fact | filters | 20 | 0.95 | 0.861 | 0.95 | 0.942 |
| qtype | number | filters | 18 | 1.0 | 0.992 | 1.0 | 0.966 |
| qtype | vague | filters | 16 | 0.875 | 0.566 | 0.875 | 0.806 |
| qtype | comparison | minilm10_128 | 14 | 0.929 | 0.521 | 1.0 | 0.796 |
| qtype | dated | minilm10_128 | 16 | 1.0 | 0.779 | 1.0 | 0.896 |
| qtype | fact | minilm10_128 | 20 | 0.9 | 0.76 | 0.95 | 0.904 |
| qtype | number | minilm10_128 | 18 | 0.889 | 0.917 | 1.0 | 0.941 |
| qtype | vague | minilm10_128 | 16 | 0.812 | 0.532 | 0.875 | 0.788 |
| qtype | comparison | minilm10_256 | 14 | 0.929 | 0.521 | 1.0 | 0.799 |
| qtype | dated | minilm10_256 | 16 | 1.0 | 0.779 | 1.0 | 0.9 |
| qtype | fact | minilm10_256 | 20 | 0.95 | 0.76 | 0.95 | 0.915 |
| qtype | number | minilm10_256 | 18 | 0.944 | 0.917 | 1.0 | 0.957 |
| qtype | vague | minilm10_256 | 16 | 0.938 | 0.532 | 0.938 | 0.795 |
| origin | generated | filters | 84 | 0.952 | 0.775 | 0.964 | 0.889 |
| origin | generated | minilm10_128 | 84 | 0.905 | 0.714 | 0.964 | 0.87 |
| origin | generated | minilm10_256 | 84 | 0.952 | 0.714 | 0.976 | 0.879 |
| bank | ecb | filters | 43 | 0.953 | 0.765 | 0.977 | 0.883 |
| bank | fed | filters | 41 | 0.951 | 0.786 | 0.951 | 0.895 |
| bank | ecb | minilm10_128 | 43 | 0.884 | 0.671 | 0.977 | 0.859 |
| bank | fed | minilm10_128 | 41 | 0.927 | 0.759 | 0.951 | 0.882 |
| bank | ecb | minilm10_256 | 43 | 0.953 | 0.671 | 1.0 | 0.87 |
| bank | fed | minilm10_256 | 41 | 0.951 | 0.759 | 0.951 | 0.888 |
| copies_source | False | filters | 76 | 0.947 | 0.768 | 0.961 | 0.884 |
| copies_source | True | filters | 8 | 1.0 | 0.836 | 1.0 | 0.936 |
| copies_source | False | minilm10_128 | 76 | 0.908 | 0.704 | 0.961 | 0.865 |
| copies_source | True | minilm10_128 | 8 | 0.875 | 0.812 | 1.0 | 0.924 |
| copies_source | False | minilm10_256 | 76 | 0.947 | 0.704 | 0.974 | 0.873 |
| copies_source | True | minilm10_256 | 8 | 1.0 | 0.812 | 1.0 | 0.937 |
