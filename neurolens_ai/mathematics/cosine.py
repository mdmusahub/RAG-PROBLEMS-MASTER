"""
FILE:      mathematics/cosine.py
PURPOSE:   Cosine similarity between two vectors (direction-sensitive,
           magnitude-invariant) -- used for embeddings.
INPUT:     Two equal-length numeric vectors (or two matrices for pairwise).
PROCESSING: cos(A,B) = (A . B) / (||A|| ||B||).
OUTPUT:    A float in [-1, 1], or a similarity matrix for many-vs-many.
WHO CALLS IT: services/embedding_service.py, pages/embedding_explorer.py,
              pages/rag_explorer.py, mathematics/mmd.py (kernel distance).
WHAT IT CALLS: nothing (leaf module, only numpy).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """cos(A,B) = (A . B) / (||A|| ||B||).

    IMPORTANT: if both vectors are L2-normalized (as
    `sentence-transformers` can do with normalize_embeddings=True), the
    plain dot product already equals the cosine similarity, since dividing
    by 1 * 1 changes nothing. This function still divides explicitly so it
    is correct even for non-normalized vectors.
    """
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    if a_arr.shape != b_arr.shape:
        raise ValueError(f"a and b must be the same length ({a_arr.shape[0]} != {b_arr.shape[0]})")
    if a_arr.size == 0:
        raise ValueError("a and b must not be empty")
    if np.isnan(a_arr).any() or np.isnan(b_arr).any():
        raise ValueError("a and b must not contain NaN values")

    norm_a = np.linalg.norm(a_arr)
    norm_b = np.linalg.norm(b_arr)
    if norm_a == 0.0 or norm_b == 0.0:
        raise ValueError("cosine similarity is undefined for a zero vector")

    similarity = float(np.dot(a_arr, b_arr) / (norm_a * norm_b))
    return float(np.clip(similarity, -1.0, 1.0))


def cosine_similarity_matrix(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> np.ndarray:
    """Pairwise cosine similarity between every row of `a` and every row of `b`."""
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    if a_arr.ndim != 2 or b_arr.ndim != 2:
        raise ValueError("a and b must be 2D arrays")
    if a_arr.shape[1] != b_arr.shape[1]:
        raise ValueError("a and b must have the same number of columns")

    norms_a = np.linalg.norm(a_arr, axis=1, keepdims=True)
    norms_b = np.linalg.norm(b_arr, axis=1, keepdims=True)
    if (norms_a == 0).any() or (norms_b == 0).any():
        raise ValueError("cosine similarity is undefined for a zero vector")

    return np.clip((a_arr / norms_a) @ (b_arr / norms_b).T, -1.0, 1.0)
