"""
FILE:      mathematics/euclidean.py
PURPOSE:   Euclidean distance between two vectors (magnitude-sensitive).
INPUT:     Two equal-length numeric vectors (or two matrices for pairwise).
PROCESSING: d(x,y) = sqrt(Σ(xi - yi)^2), implemented via numpy.linalg.norm.
OUTPUT:    A float distance, or a distance matrix for the many-vs-many case.
WHO CALLS IT: graph/input_agent.py, pages/embedding_explorer.py, mathematics/mmd.py.
WHAT IT CALLS: nothing (leaf module, only numpy).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


def euclidean_distance(x: Sequence[float], y: Sequence[float]) -> float:
    """d(x,y) = sqrt(sum((xi - yi)^2)).

    Example (from the spec): A=[1,2], B=[4,6] -> distance = 5.0
    """
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if x_arr.shape != y_arr.shape:
        raise ValueError(f"x and y must be the same length ({x_arr.shape[0]} != {y_arr.shape[0]})")
    if x_arr.size == 0:
        raise ValueError("x and y must not be empty")
    if np.isnan(x_arr).any() or np.isnan(y_arr).any():
        raise ValueError("x and y must not contain NaN values")
    if np.isinf(x_arr).any() or np.isinf(y_arr).any():
        raise ValueError("x and y must not contain infinite values")
    return float(np.linalg.norm(x_arr - y_arr))


def euclidean_distance_matrix(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> np.ndarray:
    """Pairwise Euclidean distance between every row of `a` and every row of `b`."""
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    if a_arr.ndim != 2 or b_arr.ndim != 2:
        raise ValueError("a and b must be 2D arrays")
    if a_arr.shape[1] != b_arr.shape[1]:
        raise ValueError("a and b must have the same number of columns")
    sq_a = np.sum(a_arr ** 2, axis=1).reshape(-1, 1)
    sq_b = np.sum(b_arr ** 2, axis=1).reshape(1, -1)
    sq_dist = np.maximum(sq_a + sq_b - 2.0 * (a_arr @ b_arr.T), 0.0)
    return np.sqrt(sq_dist)
