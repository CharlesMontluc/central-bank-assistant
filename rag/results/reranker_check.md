# Retrieval evaluation: reranker_check

```json
{
 "run_at": "2026-12-12T14:25:47+00:00",
 "dev": "rag/dev_questions.jsonl",
 "items": 109,
 "answerable": 83,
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
| filters | 83 | 0.831 | 0.976 | 0.747 | 0.797 | 0.897 | 0.901 | 1.0 | 0.538 | [0.940, 1.000] | [0.743, 0.849] | [1.000, 1.000] | 0.246 | 0.27 |  |  |  |  |  | 0.0 |
| bge30_256 | 83 | 0.795 | 0.988 | 0.75 | 0.784 | 0.874 | 0.89 | 1.0 | 0.308 | [0.964, 1.000] | [0.732, 0.836] | [1.000, 1.000] | 1.55 | 1.636 | filters | +0.012 [+0.000, +0.036] | -0.013 [-0.048, +0.020] | +0.000 [+0.000, +0.000] | -0.011 [-0.025, +0.003] | 0.0 |
| minilm10_256 | 83 | 0.819 | 0.964 | 0.72 | 0.717 | 0.882 | 0.874 | 1.0 | 0.462 | [0.916, 1.000] | [0.655, 0.779] | [1.000, 1.000] | 0.124 | 0.144 | filters | -0.012 [-0.060, +0.024] | -0.080 [-0.119, -0.045] | +0.000 [+0.000, +0.000] | -0.027 [-0.038, -0.016] | 0.0 |
| filters_norerank | 83 | 0.723 | 0.964 | 0.669 | 0.722 | 0.822 | 0.866 | 0.988 | 0.615 | [0.916, 1.000] | [0.660, 0.783] | [0.964, 1.000] | 0.017 | 0.035 | filters | -0.012 [-0.060, +0.036] | -0.075 [-0.114, -0.041] | -0.012 [-0.036, +0.000] | -0.035 [-0.048, -0.022] | 0.0 |

## Every arm against filters

| arm | compared_with | n | Δhit@5 | Δrecall@10 | Δdoc_hit@5 | Δndcg@10 |
|---|---|---|---|---|---|---|
| bge30_256 | filters | 83 | +0.012 [+0.000, +0.036] | -0.013 [-0.048, +0.020] | +0.000 [+0.000, +0.000] | -0.011 [-0.025, +0.003] |
| minilm10_256 | filters | 83 | -0.012 [-0.060, +0.024] | -0.080 [-0.119, -0.045] | +0.000 [+0.000, +0.000] | -0.027 [-0.038, -0.016] |
| filters_norerank | filters | 83 | -0.012 [-0.060, +0.036] | -0.075 [-0.114, -0.041] | -0.012 [-0.036, +0.000] | -0.035 [-0.048, -0.022] |

## By stratum

| stratum | value | arm | n | hit@5 | recall@10 | doc_hit@5 | ndcg@10 |
|---|---|---|---|---|---|---|---|
| kind | comparison | bge30_256 | 13 | 0.923 | 0.569 | 1.0 | 0.782 |
| kind | single | bge30_256 | 70 | 1.0 | 0.824 | 1.0 | 0.91 |
| kind | comparison | filters | 13 | 0.923 | 0.618 | 1.0 | 0.817 |
| kind | single | filters | 70 | 0.986 | 0.83 | 1.0 | 0.917 |
| kind | comparison | filters_norerank | 13 | 0.923 | 0.555 | 1.0 | 0.787 |
| kind | single | filters_norerank | 70 | 0.971 | 0.753 | 0.986 | 0.881 |
| kind | comparison | minilm10_256 | 13 | 1.0 | 0.54 | 1.0 | 0.793 |
| kind | single | minilm10_256 | 70 | 0.957 | 0.75 | 1.0 | 0.889 |
| qtype | comparison | bge30_256 | 13 | 0.923 | 0.569 | 1.0 | 0.782 |
| qtype | dated | bge30_256 | 16 | 1.0 | 0.777 | 1.0 | 0.892 |
| qtype | fact | bge30_256 | 20 | 1.0 | 0.843 | 1.0 | 0.924 |
| qtype | number | bge30_256 | 18 | 1.0 | 0.992 | 1.0 | 0.966 |
| qtype | vague | bge30_256 | 16 | 1.0 | 0.659 | 1.0 | 0.849 |
| qtype | comparison | filters | 13 | 0.923 | 0.618 | 1.0 | 0.817 |
| qtype | dated | filters | 16 | 1.0 | 0.852 | 1.0 | 0.92 |
| qtype | fact | filters | 20 | 1.0 | 0.793 | 1.0 | 0.918 |
| qtype | number | filters | 18 | 1.0 | 0.974 | 1.0 | 0.961 |
| qtype | vague | filters | 16 | 0.938 | 0.694 | 1.0 | 0.862 |
| qtype | comparison | filters_norerank | 13 | 0.923 | 0.555 | 1.0 | 0.787 |
| qtype | dated | filters_norerank | 16 | 1.0 | 0.773 | 1.0 | 0.9 |
| qtype | fact | filters_norerank | 20 | 0.95 | 0.735 | 1.0 | 0.884 |
| qtype | number | filters_norerank | 18 | 0.944 | 0.917 | 0.944 | 0.935 |
| qtype | vague | filters_norerank | 16 | 1.0 | 0.572 | 1.0 | 0.797 |
| qtype | comparison | minilm10_256 | 13 | 1.0 | 0.54 | 1.0 | 0.793 |
| qtype | dated | minilm10_256 | 16 | 1.0 | 0.773 | 1.0 | 0.884 |
| qtype | fact | minilm10_256 | 20 | 1.0 | 0.735 | 1.0 | 0.892 |
| qtype | number | minilm10_256 | 18 | 0.944 | 0.917 | 1.0 | 0.957 |
| qtype | vague | minilm10_256 | 16 | 0.875 | 0.559 | 1.0 | 0.814 |
| origin | generated | bge30_256 | 56 | 1.0 | 0.854 | 1.0 | 0.92 |
| origin | hand_verified | bge30_256 | 27 | 0.963 | 0.639 | 1.0 | 0.828 |
| origin | generated | filters | 56 | 0.982 | 0.856 | 1.0 | 0.924 |
| origin | hand_verified | filters | 27 | 0.963 | 0.676 | 1.0 | 0.854 |
| origin | generated | filters_norerank | 56 | 0.964 | 0.779 | 0.982 | 0.889 |
| origin | hand_verified | filters_norerank | 27 | 0.963 | 0.604 | 1.0 | 0.819 |
| origin | generated | minilm10_256 | 56 | 0.946 | 0.772 | 1.0 | 0.897 |
| origin | hand_verified | minilm10_256 | 27 | 1.0 | 0.604 | 1.0 | 0.827 |
| bank | ecb | bge30_256 | 42 | 0.976 | 0.77 | 1.0 | 0.884 |
| bank | fed | bge30_256 | 41 | 1.0 | 0.799 | 1.0 | 0.897 |
| bank | ecb | filters | 42 | 0.976 | 0.764 | 1.0 | 0.891 |
| bank | fed | filters | 41 | 0.976 | 0.831 | 1.0 | 0.912 |
| bank | ecb | filters_norerank | 42 | 0.929 | 0.678 | 0.976 | 0.849 |
| bank | fed | filters_norerank | 41 | 1.0 | 0.768 | 1.0 | 0.884 |
| bank | ecb | minilm10_256 | 42 | 0.976 | 0.668 | 1.0 | 0.862 |
| bank | fed | minilm10_256 | 41 | 0.951 | 0.768 | 1.0 | 0.886 |
| copies_source | False | bge30_256 | 75 | 0.987 | 0.786 | 1.0 | 0.888 |
| copies_source | True | bge30_256 | 8 | 1.0 | 0.769 | 1.0 | 0.907 |
| copies_source | False | filters | 75 | 0.973 | 0.795 | 1.0 | 0.897 |
| copies_source | True | filters | 8 | 1.0 | 0.819 | 1.0 | 0.939 |
| copies_source | False | filters_norerank | 75 | 0.96 | 0.72 | 0.987 | 0.863 |
| copies_source | True | filters_norerank | 8 | 1.0 | 0.745 | 1.0 | 0.895 |
| copies_source | False | minilm10_256 | 75 | 0.96 | 0.714 | 1.0 | 0.871 |
| copies_source | True | minilm10_256 | 8 | 1.0 | 0.745 | 1.0 | 0.902 |
