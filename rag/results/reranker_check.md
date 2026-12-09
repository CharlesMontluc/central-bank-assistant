# Retrieval evaluation: reranker_check (PRELIMINARY: generated items only, before the hand check is merged)

```json
{
 "run_at": "2026-12-09T16:39:06+00:00",
 "dev": "rag/dev/items.jsonl (provisional)",
 "items": 112,
 "answerable": 84,
 "arms": [
  "filters",
  "bge30_256",
  "minilm10_256",
  "filters_norerank"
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
| filters | 84 | 0.798 | 0.94 | 0.736 | 0.778 | 0.863 | 0.897 | 0.976 | 0.429 | [0.881, 0.988] | [0.716, 0.837] | [0.940, 1.000] | 0.245 | 0.27 |  |  |  |  |  | 0.0 |
| bge30_256 | 84 | 0.774 | 0.952 | 0.734 | 0.771 | 0.851 | 0.888 | 0.964 | 0.357 | [0.905, 0.988] | [0.712, 0.827] | [0.917, 1.000] | 1.555 | 1.673 | filters | +0.012 [+0.000, +0.036] | -0.007 [-0.046, +0.031] | -0.012 [-0.036, +0.000] | -0.009 [-0.025, +0.006] | 0.0 |
| minilm10_256 | 84 | 0.786 | 0.952 | 0.717 | 0.712 | 0.849 | 0.877 | 0.976 | 0.429 | [0.905, 0.988] | [0.646, 0.777] | [0.940, 1.000] | 0.127 | 0.145 | filters | +0.012 [-0.024, +0.060] | -0.066 [-0.108, -0.030] | +0.000 [+0.000, +0.000] | -0.020 [-0.032, -0.008] | 0.0 |
| filters_norerank | 84 | 0.679 | 0.917 | 0.649 | 0.716 | 0.784 | 0.868 | 0.964 | 0.5 | [0.857, 0.976] | [0.650, 0.780] | [0.917, 1.000] | 0.017 | 0.035 | filters | -0.024 [-0.071, +0.024] | -0.063 [-0.104, -0.027] | -0.012 [-0.036, +0.000] | -0.029 [-0.043, -0.015] | 0.0 |

## Every arm against filters

| arm | compared_with | n | Δhit@5 | Δrecall@10 | Δdoc_hit@5 | Δndcg@10 |
|---|---|---|---|---|---|---|
| bge30_256 | filters | 84 | +0.012 [+0.000, +0.036] | -0.007 [-0.046, +0.031] | -0.012 [-0.036, +0.000] | -0.009 [-0.025, +0.006] |
| minilm10_256 | filters | 84 | +0.012 [-0.024, +0.060] | -0.066 [-0.108, -0.030] | +0.000 [+0.000, +0.000] | -0.020 [-0.032, -0.008] |
| filters_norerank | filters | 84 | -0.024 [-0.071, +0.024] | -0.063 [-0.104, -0.027] | -0.012 [-0.036, +0.000] | -0.029 [-0.043, -0.015] |

## By stratum

| stratum | value | arm | n | hit@5 | recall@10 | doc_hit@5 | ndcg@10 |
|---|---|---|---|---|---|---|---|
| kind | comparison | bge30_256 | 14 | 0.929 | 0.588 | 1.0 | 0.799 |
| kind | single | bge30_256 | 70 | 0.957 | 0.808 | 0.957 | 0.906 |
| kind | comparison | filters | 14 | 0.857 | 0.568 | 1.0 | 0.808 |
| kind | single | filters | 70 | 0.957 | 0.82 | 0.971 | 0.915 |
| kind | comparison | filters_norerank | 14 | 0.857 | 0.53 | 1.0 | 0.787 |
| kind | single | filters_norerank | 70 | 0.929 | 0.753 | 0.957 | 0.884 |
| kind | comparison | minilm10_256 | 14 | 0.929 | 0.516 | 1.0 | 0.793 |
| kind | single | minilm10_256 | 70 | 0.957 | 0.751 | 0.971 | 0.894 |
| qtype | comparison | bge30_256 | 14 | 0.929 | 0.588 | 1.0 | 0.799 |
| qtype | dated | bge30_256 | 16 | 1.0 | 0.777 | 1.0 | 0.892 |
| qtype | fact | bge30_256 | 20 | 0.95 | 0.861 | 0.95 | 0.942 |
| qtype | number | bge30_256 | 18 | 1.0 | 0.992 | 1.0 | 0.966 |
| qtype | vague | bge30_256 | 16 | 0.875 | 0.566 | 0.875 | 0.806 |
| qtype | comparison | filters | 14 | 0.857 | 0.568 | 1.0 | 0.808 |
| qtype | dated | filters | 16 | 1.0 | 0.852 | 1.0 | 0.926 |
| qtype | fact | filters | 20 | 0.95 | 0.829 | 0.95 | 0.94 |
| qtype | number | filters | 18 | 1.0 | 0.974 | 1.0 | 0.961 |
| qtype | vague | filters | 16 | 0.875 | 0.604 | 0.938 | 0.819 |
| qtype | comparison | filters_norerank | 14 | 0.857 | 0.53 | 1.0 | 0.787 |
| qtype | dated | filters_norerank | 16 | 1.0 | 0.773 | 1.0 | 0.903 |
| qtype | fact | filters_norerank | 20 | 0.9 | 0.76 | 0.95 | 0.907 |
| qtype | number | filters_norerank | 18 | 0.944 | 0.917 | 0.944 | 0.935 |
| qtype | vague | filters_norerank | 16 | 0.875 | 0.539 | 0.938 | 0.779 |
| qtype | comparison | minilm10_256 | 14 | 0.929 | 0.516 | 1.0 | 0.793 |
| qtype | dated | minilm10_256 | 16 | 1.0 | 0.773 | 1.0 | 0.898 |
| qtype | fact | minilm10_256 | 20 | 0.95 | 0.76 | 0.95 | 0.915 |
| qtype | number | minilm10_256 | 18 | 0.944 | 0.917 | 1.0 | 0.957 |
| qtype | vague | minilm10_256 | 16 | 0.938 | 0.532 | 0.938 | 0.795 |
| origin | generated | bge30_256 | 84 | 0.952 | 0.771 | 0.964 | 0.888 |
| origin | generated | filters | 84 | 0.94 | 0.778 | 0.976 | 0.897 |
| origin | generated | filters_norerank | 84 | 0.917 | 0.716 | 0.964 | 0.868 |
| origin | generated | minilm10_256 | 84 | 0.952 | 0.712 | 0.976 | 0.877 |
| bank | ecb | bge30_256 | 43 | 0.953 | 0.759 | 0.977 | 0.881 |
| bank | fed | bge30_256 | 41 | 0.951 | 0.784 | 0.951 | 0.895 |
| bank | ecb | filters | 43 | 0.93 | 0.752 | 1.0 | 0.888 |
| bank | fed | filters | 41 | 0.951 | 0.806 | 0.951 | 0.906 |
| bank | ecb | filters_norerank | 43 | 0.907 | 0.676 | 0.977 | 0.852 |
| bank | fed | filters_norerank | 41 | 0.927 | 0.757 | 0.951 | 0.885 |
| bank | ecb | minilm10_256 | 43 | 0.953 | 0.669 | 1.0 | 0.868 |
| bank | fed | minilm10_256 | 41 | 0.951 | 0.757 | 0.951 | 0.887 |
| copies_source | False | bge30_256 | 76 | 0.947 | 0.764 | 0.961 | 0.883 |
| copies_source | True | bge30_256 | 8 | 1.0 | 0.836 | 1.0 | 0.936 |
| copies_source | False | filters | 76 | 0.934 | 0.764 | 0.974 | 0.889 |
| copies_source | True | filters | 8 | 1.0 | 0.914 | 1.0 | 0.974 |
| copies_source | False | filters_norerank | 76 | 0.908 | 0.705 | 0.961 | 0.861 |
| copies_source | True | filters_norerank | 8 | 1.0 | 0.812 | 1.0 | 0.931 |
| copies_source | False | minilm10_256 | 76 | 0.947 | 0.701 | 0.974 | 0.871 |
| copies_source | True | minilm10_256 | 8 | 1.0 | 0.812 | 1.0 | 0.937 |
