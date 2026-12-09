"""FAISS reading and writing, in one place because of one trap.

torch, faiss and scikit-learn each ship their own OpenMP runtime on macOS. With torch loaded, a
multi-threaded faiss search crashes the process (segfault / abort). faiss therefore runs on one thread:
an exact search over ~6,400 vectors of 384 dimensions takes about 0.1 ms per query on one core, so
nothing is lost. Always import faiss through this module.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def _faiss():
    import faiss

    faiss.omp_set_num_threads(1)
    return faiss


def write_index(vectors: np.ndarray, path: Path) -> None:
    """Store normalised vectors in an exact inner-product index (inner product = cosine)."""
    faiss = _faiss()
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(np.ascontiguousarray(vectors, dtype=np.float32))
    faiss.write_index(index, str(path))


def read_index(path: Path):
    return _faiss().read_index(str(path))
