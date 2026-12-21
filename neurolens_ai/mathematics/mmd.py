"""
FILE:      mathematics/mmd.py
PURPOSE:   Maximum Mean Discrepancy -- a kernel two-sample test measuring
           how different a reference distribution and a current
           distribution are in (embedding) vector space.
INPUT:     Two matrices of vectors (rows = samples, columns = features/embedding dims).
PROCESSING: Empirical RBF-kernel estimator of MMD^2(P,Q) = ||mu_P - mu_Q||^2_H.
           Always operates on the ORIGINAL feature/embedding vectors --
           never on a 3D projection used only for visualization (spec
           section 17), which is why this module has no dependency on
           visualization/embedding_3d.py.
OUTPUT:    An MMDResult with mmd, mmd_squared, the kernel bandwidth used,
           and a configurable drift-status label.
WHO CALLS IT: graph/input_agent.py, pages/mmd_analyzer.py, pages/drift_monitor.py.
WHAT IT CALLS: mathematics/euclidean.euclidean_distance_matrix.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from mathematics.euclidean import euclidean_distance_matrix

DEFAULT_MMD_THRESHOLDS = {"normal_max": 0.05, "warning_max": 0.15}


@dataclass
class MMDResult:
    mmd_squared: float
    mmd: float
    gamma: float
    m: int
    n: int
    drift_status: str
    within_reference: float = 0.0
    within_current: float = 0.0
    between_samples: float = 0.0


def classify_mmd(mmd: float, thresholds: dict | None = None) -> str:
    t = thresholds or DEFAULT_MMD_THRESHOLDS
    if mmd < t["normal_max"]:
        return "NORMAL"
    if mmd < t["warning_max"]:
        return "WARNING"
    return "CRITICAL"


def _median_heuristic_gamma(pooled: np.ndarray) -> float:
    dists = euclidean_distance_matrix(pooled, pooled)
    iu = np.triu_indices_from(dists, k=1)
    nonzero = dists[iu][dists[iu] > 0]
    if nonzero.size == 0:
        return 1.0
    sigma = float(np.median(nonzero))
    return 1.0 / (2.0 * sigma ** 2) if sigma > 0 else 1.0


def _rbf_kernel(a: np.ndarray, b: np.ndarray, gamma: float) -> np.ndarray:
    return np.exp(-gamma * (euclidean_distance_matrix(a, b) ** 2))


def calculate_mmd(
    reference_vectors: np.ndarray,
    current_vectors: np.ndarray,
    gamma: float | None = None,
    thresholds: dict | None = None,
) -> MMDResult:
    """Unbiased (U-statistic, diagonal-excluded) empirical MMD^2 estimator
    with an RBF kernel. `gamma` defaults to the median-heuristic bandwidth
    computed over the pooled reference+current sample.
    """
    x = np.asarray(reference_vectors, dtype=np.float64)
    y = np.asarray(current_vectors, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError("reference_vectors and current_vectors must be 2D arrays")
    if x.shape[0] == 0 or y.shape[0] == 0:
        raise ValueError("reference_vectors and current_vectors must each contain at least one row")
    if x.shape[1] != y.shape[1]:
        raise ValueError(f"reference_vectors and current_vectors must have the same dimension ({x.shape[1]} != {y.shape[1]})")
    if np.isnan(x).any() or np.isnan(y).any() or np.isinf(x).any() or np.isinf(y).any():
        raise ValueError("reference_vectors and current_vectors must not contain NaN/Inf")
    if x.shape[0] < 2 or y.shape[0] < 2:
        raise ValueError("the unbiased MMD estimator requires at least 2 samples in each group")

    m, n = x.shape[0], y.shape[0]
    resolved_gamma = gamma if gamma is not None else _median_heuristic_gamma(np.vstack([x, y]))
    if resolved_gamma <= 0:
        raise ValueError("gamma must be positive")

    k_xx = _rbf_kernel(x, x, resolved_gamma)
    k_yy = _rbf_kernel(y, y, resolved_gamma)
    k_xy = _rbf_kernel(x, y, resolved_gamma)

    term_xx = (k_xx.sum() - np.trace(k_xx)) / (m * (m - 1))
    term_yy = (k_yy.sum() - np.trace(k_yy)) / (n * (n - 1))
    term_xy = k_xy.mean()

    mmd_squared = float(term_xx + term_yy - 2.0 * term_xy)
    mmd = float(math.sqrt(max(mmd_squared, 0.0)))

    return MMDResult(
        mmd_squared=mmd_squared,
        mmd=mmd,
        gamma=float(resolved_gamma),
        m=m,
        n=n,
        drift_status=classify_mmd(mmd, thresholds),
        within_reference=float(term_xx),
        within_current=float(term_yy),
        between_samples=float(term_xy),
    )

