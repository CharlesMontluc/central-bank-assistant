"""Retrieval over the built index: dense (bge-small) and BM25, each with an optional row mask (filters).

    index = load_index()
    hits = dense_search(index, "wage growth in the euro area", k=10)            # [Hit(row, score), ...]
    hits = bm25_search(index, "wage growth", k=10, mask=meeting_mask(index, "ecb", ["2024-06-06"]))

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


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def load_index(index_dir: Path = config.INDEX_DIR) -> SearchIndex:
    from sentence_transformers import SentenceTransformer

    passages = pd.read_parquet(index_dir / config.PASSAGES_FILE)
    vectors = read_vectors(index_dir / config.INDEX_FILE)
    if len(vectors) != len(passages):
        raise ValueError(f"index has {len(vectors)} vectors but passages.parquet has {len(passages)} rows: "
                         "rebuild with `python -m rag.build_index`")
    texts = [corpus.indexed_text(title, text) for title, text in zip(passages["title"], passages["text"])]
    return SearchIndex(passages, vectors, BM25Okapi([tokenize(t) for t in texts]),
                       SentenceTransformer(config.EMBED_MODEL, device="cpu"))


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


def meeting_mask(index: SearchIndex, bank: str, meeting_dates: list[str]) -> np.ndarray:
    """Rows of one bank's documents from the given meetings (all document types)."""
    p = index.passages
    return ((p["bank"] == bank) & p["meeting_date"].isin(meeting_dates) & p["is_meeting"]).to_numpy()
