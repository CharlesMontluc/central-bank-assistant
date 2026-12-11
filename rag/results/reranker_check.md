# Retrieval evaluation: reranker_check

```json
{
 "run_at": "2026-12-11T10:37:05+00:00",
 "dev": "rag/dev_questions.jsonl",
 "items": 109,
 "answerable": 83,
 "arms": [
  "filters",
  "bge30_256",
  "minilm10_256",
  "filters_norerank"
 ],
 "judged_outside_pool": 34,
 "judge_api_calls": 34,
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
| filters | 83 | 0.831 | 0.976 | 0.747 | 0.798 | 0.897 | 0.901 | 1.0 | 0.538 | [0.940, 1.000] | [0.744, 0.850] | [1.000, 1.000] | 0.243 | 0.265 |  |  |  |  |  | 0.0 |
| bge30_256 | 83 | 0.795 | 0.988 | 0.75 | 0.785 | 0.874 | 0.89 | 1.0 | 0.308 | [0.964, 1.000] | [0.733, 0.837] | [1.000, 1.000] | 1.554 | 1.623 | filters | +0.012 [+0.000, +0.036] | -0.013 [-0.048, +0.020] | +0.000 [+0.000, +0.000] | -0.011 [-0.025, +0.002] | 0.014 |
| minilm10_256 | 83 | 0.819 | 0.964 | 0.72 | 0.718 | 0.882 | 0.874 | 1.0 | 0.462 | [0.916, 1.000] | [0.655, 0.780] | [1.000, 1.000] | 0.131 | 0.154 | filters | -0.012 [-0.060, +0.024] | -0.080 [-0.120, -0.046] | +0.000 [+0.000, +0.000] | -0.027 [-0.038, -0.016] | 0.028 |
| filters_norerank | 83 | 0.723 | 0.964 | 0.669 | 0.723 | 0.822 | 0.866 | 0.988 | 0.615 | [0.916, 1.000] | [0.661, 0.784] | [0.964, 1.000] | 0.02 | 0.041 | filters | -0.012 [-0.060, +0.036] | -0.075 [-0.115, -0.041] | -0.012 [-0.036, +0.000] | -0.035 [-0.048, -0.022] | 0.025 |

## Every arm against filters

| arm | compared_with | n | Δhit@5 | Δrecall@10 | Δdoc_hit@5 | Δndcg@10 |
|---|---|---|---|---|---|---|
| bge30_256 | filters | 83 | +0.012 [+0.000, +0.036] | -0.013 [-0.048, +0.020] | +0.000 [+0.000, +0.000] | -0.011 [-0.025, +0.002] |
| minilm10_256 | filters | 83 | -0.012 [-0.060, +0.024] | -0.080 [-0.120, -0.046] | +0.000 [+0.000, +0.000] | -0.027 [-0.038, -0.016] |
| filters_norerank | filters | 83 | -0.012 [-0.060, +0.036] | -0.075 [-0.115, -0.041] | -0.012 [-0.036, +0.000] | -0.035 [-0.048, -0.022] |

## By stratum

| stratum | value | arm | n | hit@5 | recall@10 | doc_hit@5 | ndcg@10 |
|---|---|---|---|---|---|---|---|
| kind | comparison | bge30_256 | 13 | 0.923 | 0.576 | 1.0 | 0.785 |
| kind | single | bge30_256 | 70 | 1.0 | 0.824 | 1.0 | 0.91 |
| kind | comparison | filters | 13 | 0.923 | 0.625 | 1.0 | 0.82 |
| kind | single | filters | 70 | 0.986 | 0.83 | 1.0 | 0.916 |
| kind | comparison | filters_norerank | 13 | 0.923 | 0.56 | 1.0 | 0.789 |
| kind | single | filters_norerank | 70 | 0.971 | 0.753 | 0.986 | 0.88 |
| kind | comparison | minilm10_256 | 13 | 1.0 | 0.545 | 1.0 | 0.795 |
| kind | single | minilm10_256 | 70 | 0.957 | 0.75 | 1.0 | 0.889 |
| qtype | comparison | bge30_256 | 13 | 0.923 | 0.576 | 1.0 | 0.785 |
| qtype | dated | bge30_256 | 16 | 1.0 | 0.777 | 1.0 | 0.89 |
| qtype | fact | bge30_256 | 20 | 1.0 | 0.843 | 1.0 | 0.924 |
| qtype | number | bge30_256 | 18 | 1.0 | 0.992 | 1.0 | 0.966 |
| qtype | vague | bge30_256 | 16 | 1.0 | 0.659 | 1.0 | 0.849 |
| qtype | comparison | filters | 13 | 0.923 | 0.625 | 1.0 | 0.82 |
| qtype | dated | filters | 16 | 1.0 | 0.852 | 1.0 | 0.92 |
| qtype | fact | filters | 20 | 1.0 | 0.793 | 1.0 | 0.916 |
| qtype | number | filters | 18 | 1.0 | 0.974 | 1.0 | 0.961 |
| qtype | vague | filters | 16 | 0.938 | 0.694 | 1.0 | 0.862 |
| qtype | comparison | filters_norerank | 13 | 0.923 | 0.56 | 1.0 | 0.789 |
| qtype | dated | filters_norerank | 16 | 1.0 | 0.773 | 1.0 | 0.9 |
| qtype | fact | filters_norerank | 20 | 0.95 | 0.735 | 1.0 | 0.882 |
| qtype | number | filters_norerank | 18 | 0.944 | 0.917 | 0.944 | 0.935 |
| qtype | vague | filters_norerank | 16 | 1.0 | 0.572 | 1.0 | 0.797 |
| qtype | comparison | minilm10_256 | 13 | 1.0 | 0.545 | 1.0 | 0.795 |
| qtype | dated | minilm10_256 | 16 | 1.0 | 0.773 | 1.0 | 0.884 |
| qtype | fact | minilm10_256 | 20 | 1.0 | 0.735 | 1.0 | 0.892 |
| qtype | number | minilm10_256 | 18 | 0.944 | 0.917 | 1.0 | 0.957 |
| qtype | vague | minilm10_256 | 16 | 0.875 | 0.559 | 1.0 | 0.814 |
| origin | generated | bge30_256 | 56 | 1.0 | 0.854 | 1.0 | 0.92 |
| origin | hand_verified | bge30_256 | 27 | 0.963 | 0.643 | 1.0 | 0.829 |
| origin | generated | filters | 56 | 0.982 | 0.856 | 1.0 | 0.924 |
| origin | hand_verified | filters | 27 | 0.963 | 0.679 | 1.0 | 0.855 |
| origin | generated | filters_norerank | 56 | 0.964 | 0.779 | 0.982 | 0.889 |
| origin | hand_verified | filters_norerank | 27 | 0.963 | 0.607 | 1.0 | 0.819 |
| origin | generated | minilm10_256 | 56 | 0.946 | 0.772 | 1.0 | 0.897 |
| origin | hand_verified | minilm10_256 | 27 | 1.0 | 0.607 | 1.0 | 0.829 |
| bank | ecb | bge30_256 | 42 | 0.976 | 0.772 | 1.0 | 0.883 |
| bank | fed | bge30_256 | 41 | 1.0 | 0.799 | 1.0 | 0.897 |
| bank | ecb | filters | 42 | 0.976 | 0.766 | 1.0 | 0.892 |
| bank | fed | filters | 41 | 0.976 | 0.831 | 1.0 | 0.911 |
| bank | ecb | filters_norerank | 42 | 0.929 | 0.679 | 0.976 | 0.85 |
| bank | fed | filters_norerank | 41 | 1.0 | 0.768 | 1.0 | 0.883 |
| bank | ecb | minilm10_256 | 42 | 0.976 | 0.67 | 1.0 | 0.863 |
| bank | fed | minilm10_256 | 41 | 0.951 | 0.768 | 1.0 | 0.886 |
| copies_source | False | bge30_256 | 75 | 0.987 | 0.787 | 1.0 | 0.888 |
| copies_source | True | bge30_256 | 8 | 1.0 | 0.769 | 1.0 | 0.907 |
| copies_source | False | filters | 75 | 0.973 | 0.796 | 1.0 | 0.898 |
| copies_source | True | filters | 8 | 1.0 | 0.819 | 1.0 | 0.935 |
| copies_source | False | filters_norerank | 75 | 0.96 | 0.721 | 0.987 | 0.864 |
| copies_source | True | filters_norerank | 8 | 1.0 | 0.745 | 1.0 | 0.89 |
| copies_source | False | minilm10_256 | 75 | 0.96 | 0.715 | 1.0 | 0.871 |
| copies_source | True | minilm10_256 | 8 | 1.0 | 0.745 | 1.0 | 0.902 |
