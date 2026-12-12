"""Retrieval over the built index: dense (bge-small), BM25, their fusion, and a cross-encoder reranker.

    index = load_index(with_reranker=True)
    hits = dense_search(index, "wage growth in the euro area", k=10)            # [Hit(row, score), ...]
    hits = bm25_search(index, "wage growth", k=10, mask=meeting_mask(index, "ecb", ["2024-06-06"]))
    hits = rerank(index, query, hybrid_search(index, query, k=config.RERANK_N))   # score in [0, 1]

Row i of index.passages is row i of rag/index.faiss. Dense search is exact: the stored vectors are read
from the FAISS file once and scored with one matrix product (same results as IndexFlatIP; faiss never
searches, see rag/vector_index.py), which makes filtering a boolean mask. BM25 indexes the same
"[context] text" that is embedded.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from rag import config, corpus
from rag.vector_index import read_vectors

# Function words only: numbers, "not", "above" and "below" carry meaning in policy texts.
STOPWORDS = frozenset("""a an and are as at be been by did do does for from had has have how in is it its of on
or that the their them there these this those to was were what when which who why will with would""".split())
TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


class Hit(NamedTuple):
    row: int
    score: float


@dataclass
class SearchIndex:
    passages: pd.DataFrame
    vectors: np.ndarray          # (n_passages, dim), normalised float32
    bm25: BM25Okapi
    embedder: object             # SentenceTransformer, loaded once
    texts: list[str] | None = None   # "[context] text" of each row: what is embedded, searched and reranked
    reranker: object = None      # CrossEncoder, when loaded


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def load_index(index_dir: Path = config.INDEX_DIR, with_reranker: bool = False) -> SearchIndex:
    from sentence_transformers import SentenceTransformer

    passages = pd.read_parquet(index_dir / config.PASSAGES_FILE)
    vectors = read_vectors(index_dir / config.INDEX_FILE)
    if len(vectors) != len(passages):
        raise ValueError(f"index has {len(vectors)} vectors but passages.parquet has {len(passages)} rows: "
                         "rebuild with `python -m rag.build_index`")
    texts = [corpus.indexed_text(title, text) for title, text in zip(passages["title"], passages["text"])]
    return SearchIndex(passages, vectors, BM25Okapi([tokenize(t) for t in texts]),
                       SentenceTransformer(config.EMBED_MODEL, device="cpu"), texts,
                       load_reranker(config.RERANK_MAX_LENGTH, config.RERANK_MODEL, config.RERANK_INT8)
                       if with_reranker else None)


def load_reranker(max_length: int = config.RERANK_MAX_LENGTH, model: str = config.RERANK_MODEL,
                  int8: bool = config.RERANK_INT8):
    import platform

    import torch
    from sentence_transformers import CrossEncoder

    # Sigmoid made explicit (it is the library default for one-label models): scores land in [0, 1].
    reranker = CrossEncoder(model, device="cpu", max_length=max_length, activation_fn=torch.nn.Sigmoid())
    if int8:   # qnnpack on ARM (Apple), fbgemm on x86 (Space, Colab)
        torch.backends.quantized.engine = "qnnpack" if platform.machine() in ("arm64", "aarch64") else "fbgemm"
        # in place: assigning a new module to reranker.model breaks sentence-transformers' module chain
        torch.ao.quantization.quantize_dynamic(reranker.model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
    return reranker


def embed_query(index: SearchIndex, query: str) -> np.ndarray:
    return index.embedder.encode(config.EMBED_QUERY_PREFIX + query, normalize_embeddings=True,
                                 convert_to_numpy=True).astype(np.float32)


def top_k(scores: np.ndarray, k: int, mask: np.ndarray | None = None) -> list[Hit]:
    """Best k rows by score (ties broken by row), restricted to mask when given."""
    rows = np.flatnonzero(mask) if mask is not None else np.arange(len(scores))
    if len(rows) == 0:
        return []
    order = np.lexsort((rows, -scores[rows]))[:k]
    return [Hit(int(rows[i]), float(scores[rows[i]])) for i in order]


def dense_search(index: SearchIndex, query: str, k: int, mask: np.ndarray | None = None) -> list[Hit]:
    return top_k(index.vectors @ embed_query(index, query), k, mask)


def bm25_search(index: SearchIndex, query: str, k: int, mask: np.ndarray | None = None) -> list[Hit]:
    tokens = tokenize(query)
    if not tokens:
        return []
    scores = np.asarray(index.bm25.get_scores(tokens), dtype=np.float64)
    matching = scores > 0     # rows sharing no term with the query are not hits
    return top_k(scores, k, matching if mask is None else mask & matching)


def rrf_fuse(rankings: list[list[Hit]], k: int = config.RRF_K) -> list[Hit]:
    """Reciprocal rank fusion: score(row) = sum over rankings of 1 / (k + rank). Best first, ties by row."""
    scores: dict[int, float] = {}
    for hits in rankings:
        for rank, hit in enumerate(hits, 1):
            scores[hit.row] = scores.get(hit.row, 0.0) + 1.0 / (k + rank)
    return [Hit(row, score) for row, score in sorted(scores.items(), key=lambda item: (-item[1], item[0]))]


def hybrid_search(index: SearchIndex, query: str, k: int, mask: np.ndarray | None = None,
                  extra_queries: tuple[str, ...] = ()) -> list[Hit]:
    """Dense and BM25 rankings of the query (and of any rewrite of it) fused by RRF."""
    n = config.HYBRID_CANDIDATES
    rankings = []
    for q in (query, *extra_queries):
        rankings += [dense_search(index, q, n, mask), bm25_search(index, q, n, mask)]
    return rrf_fuse(rankings)[:k]


def rerank(index: SearchIndex, query: str, hits: list[Hit], top_n: int = config.RERANK_N,
           reranker=None) -> list[Hit]:
    """The first top_n hits re-ordered by the cross-encoder (index.reranker unless another is given);
    score = sigmoid(logit) in [0, 1]."""
    candidates = hits[:top_n]
    if not candidates:
        return []
    scores = (reranker or index.reranker).predict([(query, index.texts[h.row]) for h in candidates], batch_size=32,
                                    show_progress_bar=False)
    return sorted((Hit(h.row, float(s)) for h, s in zip(candidates, scores)), key=lambda h: (-h.score, h.row))


def meeting_mask(index: SearchIndex, bank: str, meeting_dates: list[str]) -> np.ndarray:
    """Rows of one bank's documents from the given meetings (all document types)."""
    p = index.passages
    return ((p["bank"] == bank) & p["meeting_date"].isin(meeting_dates) & p["is_meeting"]).to_numpy()
