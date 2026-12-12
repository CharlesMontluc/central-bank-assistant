# Retrieval evaluation: query_understanding

```json
{
 "run_at": "2026-12-12T14:27:05+00:00",
 "dev": "rag/dev_questions.jsonl",
 "items": 109,
 "answerable": 83,
 "arms": [
  "filters_noperiods",
  "filters",
  "filters_rewrite"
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
| filters_noperiods | 83 | 0.771 | 0.976 | 0.693 | 0.74 | 0.858 | 0.873 | 1.0 | 0.538 | [0.940, 1.000] | [0.676, 0.802] | [1.000, 1.000] | 0.249 | 0.282 |  |  |  |  |  | 0.0 |
| filters | 83 | 0.831 | 0.976 | 0.747 | 0.797 | 0.897 | 0.901 | 1.0 | 0.538 | [0.940, 1.000] | [0.743, 0.849] | [1.000, 1.000] | 0.254 | 0.28 | filters_noperiods | +0.000 [+0.000, +0.000] | +0.057 [+0.027, +0.095] | +0.000 [+0.000, +0.000] | +0.028 [+0.013, +0.047] | 0.0 |
| filters_rewrite | 83 | 0.855 | 1.0 | 0.755 | 0.825 | 0.918 | 0.91 | 1.0 | 0.615 | [1.000, 1.000] | [0.775, 0.873] | [1.000, 1.000] | 0.278 | 0.325 | filters | +0.024 [+0.000, +0.060] | +0.028 [+0.003, +0.054] | +0.000 [+0.000, +0.000] | +0.009 [-0.000, +0.020] | 0.0 |

## Every arm against filters_noperiods

| arm | compared_with | n | Δhit@5 | Δrecall@10 | Δdoc_hit@5 | Δndcg@10 |
|---|---|---|---|---|---|---|
| filters | filters_noperiods | 83 | +0.000 [+0.000, +0.000] | +0.057 [+0.027, +0.095] | +0.000 [+0.000, +0.000] | +0.028 [+0.013, +0.047] |
| filters_rewrite | filters_noperiods | 83 | +0.024 [+0.000, +0.060] | +0.085 [+0.047, +0.127] | +0.000 [+0.000, +0.000] | +0.037 [+0.020, +0.057] |

## By stratum

| stratum | value | arm | n | hit@5 | recall@10 | doc_hit@5 | ndcg@10 |
|---|---|---|---|---|---|---|---|
| kind | comparison | filters | 13 | 0.923 | 0.618 | 1.0 | 0.817 |
| kind | single | filters | 70 | 0.986 | 0.83 | 1.0 | 0.917 |
| kind | comparison | filters_noperiods | 13 | 0.923 | 0.618 | 1.0 | 0.817 |
| kind | single | filters_noperiods | 70 | 0.986 | 0.762 | 1.0 | 0.883 |
| kind | comparison | filters_rewrite | 13 | 1.0 | 0.657 | 1.0 | 0.83 |
| kind | single | filters_rewrite | 70 | 1.0 | 0.856 | 1.0 | 0.925 |
| qtype | comparison | filters | 13 | 0.923 | 0.618 | 1.0 | 0.817 |
| qtype | dated | filters | 16 | 1.0 | 0.852 | 1.0 | 0.92 |
| qtype | fact | filters | 20 | 1.0 | 0.793 | 1.0 | 0.918 |
| qtype | number | filters | 18 | 1.0 | 0.974 | 1.0 | 0.961 |
| qtype | vague | filters | 16 | 0.938 | 0.694 | 1.0 | 0.862 |
| qtype | comparison | filters_noperiods | 13 | 0.923 | 0.618 | 1.0 | 0.817 |
| qtype | dated | filters_noperiods | 16 | 1.0 | 0.852 | 1.0 | 0.92 |
| qtype | fact | filters_noperiods | 20 | 1.0 | 0.793 | 1.0 | 0.918 |
| qtype | number | filters_noperiods | 18 | 1.0 | 0.974 | 1.0 | 0.961 |
| qtype | vague | filters_noperiods | 16 | 0.938 | 0.397 | 1.0 | 0.716 |
| qtype | comparison | filters_rewrite | 13 | 1.0 | 0.657 | 1.0 | 0.83 |
| qtype | dated | filters_rewrite | 16 | 1.0 | 0.884 | 1.0 | 0.927 |
| qtype | fact | filters_rewrite | 20 | 1.0 | 0.809 | 1.0 | 0.92 |
| qtype | number | filters_rewrite | 18 | 1.0 | 0.983 | 1.0 | 0.964 |
| qtype | vague | filters_rewrite | 16 | 1.0 | 0.745 | 1.0 | 0.887 |
| origin | generated | filters | 56 | 0.982 | 0.856 | 1.0 | 0.924 |
| origin | hand_verified | filters | 27 | 0.963 | 0.676 | 1.0 | 0.854 |
| origin | generated | filters_noperiods | 56 | 0.982 | 0.789 | 1.0 | 0.892 |
| origin | hand_verified | filters_noperiods | 27 | 0.963 | 0.637 | 1.0 | 0.833 |
| origin | generated | filters_rewrite | 56 | 1.0 | 0.883 | 1.0 | 0.933 |
| origin | hand_verified | filters_rewrite | 27 | 1.0 | 0.706 | 1.0 | 0.864 |
| bank | ecb | filters | 42 | 0.976 | 0.764 | 1.0 | 0.891 |
| bank | fed | filters | 41 | 0.976 | 0.831 | 1.0 | 0.912 |
| bank | ecb | filters_noperiods | 42 | 0.976 | 0.697 | 1.0 | 0.855 |
| bank | fed | filters_noperiods | 41 | 0.976 | 0.784 | 1.0 | 0.891 |
| bank | ecb | filters_rewrite | 42 | 1.0 | 0.79 | 1.0 | 0.899 |
| bank | fed | filters_rewrite | 41 | 1.0 | 0.861 | 1.0 | 0.922 |
| copies_source | False | filters | 75 | 0.973 | 0.795 | 1.0 | 0.897 |
| copies_source | True | filters | 8 | 1.0 | 0.819 | 1.0 | 0.939 |
| copies_source | False | filters_noperiods | 75 | 0.973 | 0.731 | 1.0 | 0.866 |
| copies_source | True | filters_noperiods | 8 | 1.0 | 0.819 | 1.0 | 0.939 |
| copies_source | False | filters_rewrite | 75 | 1.0 | 0.83 | 1.0 | 0.908 |
| copies_source | True | filters_rewrite | 8 | 1.0 | 0.777 | 1.0 | 0.928 |
