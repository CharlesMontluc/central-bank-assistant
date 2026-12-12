"""Retrieval latency on CPU, per stage, with torch on 2 threads like the 2-vCPU Space.

    python -m rag.bench_latency --provisional       # -> rag/results/latency.json

- Cold start: loading the index, the embedder and the reranker from the local model cache, then the
  first (warm-up) query. A new Space also downloads the models once (bge-small 135 MB, bge-reranker-base
  1,134 MB).
- Per stage, over every dev question: query embedding, dense scoring, BM25, fusion, reranking of 30 and
  of 20 passages at the configured max_length, of 30 passages at the other length (256 or 512), and of 30
  passages with the fallback reranker (FALLBACK_RERANK_MODEL).
- Two concurrent questions: two threads each running hybrid search + reranking; the latency each question
  sees, against one question at a time.
--variants minilm15_128,bge15_128_int8,... times rerankers named as in eval_retrieval (<model><passages>_<max
tokens>[_int8]) on the same fused candidates, with their load time; --only-variants skips the default stages
and the concurrency check (and does not load the default reranker), for slow machines such as Colab.
Rule (plan, correction 7b.5): keep RERANK_N = 30 if its p95 is at most 3 s, else 20, else no reranker; the
Colab benchmark runs only if the 30-passage p95 is 2.1 s or more here. An Apple M4 core is faster than a
Space vCPU, so the check on the Space with Part D still has the last word.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from rag import config
from rag.retrieve import (bm25_search, embed_query, hybrid_search, load_index, load_reranker, rerank, rrf_fuse,
                          top_k)

RERANK_BUDGET_S = 3.0
COLAB_THRESHOLD_S = 2.1
CONCURRENT_PAIRS = 20


def stats(seconds: list[float]) -> dict:
    return {"n": len(seconds), "p50": round(float(np.percentile(seconds, 50)), 3),
            "p95": round(float(np.percentile(seconds, 95)), 3), "max": round(max(seconds), 3)}


def reranker_rule(p95_30: float, p95_20: float) -> dict:
    keep = 30 if p95_30 <= RERANK_BUDGET_S else 20 if p95_20 <= RERANK_BUDGET_S else 0
    return {"rerank_n": keep, "colab_benchmark_needed": p95_30 >= COLAB_THRESHOLD_S,
            "rule": f"30 if p95 <= {RERANK_BUDGET_S} s, else 20, else no reranker"}


def stage_times(index, questions: list[str], other_reranker, fallback_reranker) -> dict[str, list[float]]:
    other = f"rerank30_len{other_reranker.max_length}"
    out: dict[str, list[float]] = {s: [] for s in ("embed", "dense", "bm25", "fusion", "rerank30", "rerank20",
                                                    other, "rerank30_fallback", "total_with_rerank30")}

    def clock(stage: str, fn, *args):
        start = time.perf_counter()
        result = fn(*args)
        out[stage].append(time.perf_counter() - start)
        return result

    for q in questions:
        vector = clock("embed", embed_query, index, q)
        dense = clock("dense", lambda: top_k(index.vectors @ vector, config.HYBRID_CANDIDATES))
        bm25 = clock("bm25", bm25_search, index, q, config.HYBRID_CANDIDATES)
        fused = clock("fusion", rrf_fuse, [dense, bm25])
        clock("rerank30", rerank, index, q, fused, 30)
        clock("rerank20", rerank, index, q, fused, 20)
        clock(other, rerank, index, q, fused, 30, other_reranker)
        clock("rerank30_fallback", rerank, index, q, fused, 30, fallback_reranker)
        out["total_with_rerank30"].append(sum(out[s][-1] for s in ("embed", "dense", "bm25", "fusion", "rerank30")))
    return out


def concurrency(index, questions: list[str]) -> dict:
    def one(q: str) -> float:
        start = time.perf_counter()
        rerank(index, q, hybrid_search(index, q, config.RERANK_N))
        return time.perf_counter() - start

    pairs = questions[:2 * CONCURRENT_PAIRS]
    alone = [one(q) for q in pairs]
    with ThreadPoolExecutor(max_workers=2) as pool:
        together = list(pool.map(one, pairs))
    return {"one_at_a_time": stats(alone), "two_concurrent": stats(together)}


def variant_times(index, questions: list[str], names: list[str]) -> dict:
    """Load time, rerank time and full retrieval time (search + rerank) of each named variant."""
    from rag.eval_retrieval import VARIANT

    out = {}
    for name in names:
        model, n, max_length, int8 = VARIANT.match(name).groups()
        start = time.perf_counter()
        reranker = load_reranker(int(max_length), config.RERANKERS[model], bool(int8))
        reranker.predict([("warm-up", "warm-up")], show_progress_bar=False)
        load = time.perf_counter() - start
        rerank_s, total_s = [], []
        for q in questions:
            start = time.perf_counter()
            fused = hybrid_search(index, q, int(n))
            searched = time.perf_counter()
            rerank(index, q, fused, int(n), reranker)
            rerank_s.append(time.perf_counter() - searched)
            total_s.append(time.perf_counter() - start)
        out[name] = {"load_s": round(load, 2), "rerank_s": stats(rerank_s), "retrieval_s": stats(total_s),
                     "rerank_p95_within_3s": stats(rerank_s)["p95"] <= RERANK_BUDGET_S}
        print(name, json.dumps(out[name]), flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--provisional", action="store_true", help="use rag/dev/items.jsonl before the hand check")
    parser.add_argument("--limit", type=int, help="only this many dev questions, evenly spread (e.g. on Colab)")
    parser.add_argument("--variants", default="", help="comma-separated reranker variants, e.g. minilm15_128")
    parser.add_argument("--only-variants", action="store_true", help="skip the default stages and concurrency")
    args = parser.parse_args()

    start = time.perf_counter()
    import torch

    torch.set_num_threads(config.EVAL_THREADS)
    from rag.eval_retrieval import load_dev

    if args.only_variants:
        index = load_index(with_reranker=False)
        questions = [item["question"] for item in load_dev(args.provisional)]
        if args.limit:
            questions = questions[::max(1, len(questions) // args.limit)][:args.limit]
        result = {"machine": f"{platform.machine()} {platform.platform()}", "torch_threads": torch.get_num_threads(),
                  "questions": len(questions), "index_load_s": round(time.perf_counter() - start, 2),
                  "variants": variant_times(index, questions, [v for v in args.variants.split(",") if v])}
        config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        (config.RESULTS_DIR / "latency_variants.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=1))
        return
    index = load_index(with_reranker=True)
    loaded = time.perf_counter()
    rerank(index, "What did the ECB decide?", hybrid_search(index, "What did the ECB decide?", config.RERANK_N))
    warm = time.perf_counter()
    questions = [item["question"] for item in load_dev(args.provisional)]
    if args.limit:
        questions = questions[::max(1, len(questions) // args.limit)][:args.limit]
    other = load_reranker(512 if config.RERANK_MAX_LENGTH != 512 else 256)
    fallback = load_reranker(model=config.FALLBACK_RERANK_MODEL)
    for model in (other, fallback):
        model.predict([("warm-up", "warm-up")], show_progress_bar=False)
    stages = {stage: stats(values) for stage, values in stage_times(index, questions, other, fallback).items()}
    result = {
        "machine": f"{platform.machine()} {platform.platform()}", "torch_threads": torch.get_num_threads(),
        "rerank_max_length": config.RERANK_MAX_LENGTH, "questions": len(questions),
        "cold_start_s": {"load_index_and_models": round(loaded - start, 2), "first_query": round(warm - loaded, 2)},
        "stages_s": stages, "concurrency_s": concurrency(index, questions),
        "decision": reranker_rule(stages["rerank30"]["p95"], stages["rerank20"]["p95"]),
    }
    if args.variants:
        result["variants"] = variant_times(index, questions, args.variants.split(","))
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / "latency.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
