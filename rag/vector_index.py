"""FAISS storage of the passage vectors, in one place because of one trap.

torch and faiss each ship their own OpenMP runtime on macOS, and the process dies once both runtimes are
initialised. Probed on 9 Dec 2026: a faiss search or faiss.omp_set_num_threads after torch has run
-> "OMP: Error #15" abort; any faiss call (even read_index) before torch has run -> segfault at torch's
first parallel operation. So:
- torch's runtime is initialised before faiss is imported (below);
- faiss only stores and loads the vectors, it never searches. retrieve.py scores them with one matrix
  product, which gives exactly the IndexFlatIP results (6,400 x 384 floats: about 1 ms).
Always go through this module; it never hands out a faiss index object.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def _faiss():
    import torch

    torch.get_num_threads()   # initialises torch's OpenMP runtime before faiss loads its own
    import faiss

    return faiss


def write_index(vectors: np.ndarray, path: Path) -> None:
    """Store normalised vectors in an exact inner-product index (inner product = cosine)."""
    faiss = _faiss()
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(np.ascontiguousarray(vectors, dtype=np.float32))
    faiss.write_index(index, str(path))


def read_vectors(path: Path) -> np.ndarray:
    """The stored vectors, (n_passages, dim) float32; row i is row i of passages.parquet."""
    index = _faiss().read_index(str(path))
    return index.reconstruct_n(0, index.ntotal)
