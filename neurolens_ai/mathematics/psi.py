"""
FILE:      mathematics/psi.py
PURPOSE:   Population Stability Index -- detects categorical/binned
           distribution shift between a reference sample and a current sample.
INPUT:     Two sequences of raw category labels, or two count/percentage
           vectors over the same bins.
PROCESSING: PSI = Σ (Current% - Reference%) * ln(Current% / Reference%),
           with a small epsilon floor to keep the log/division defined
           when a bin has zero observations in either sample.
OUTPUT:    A PSIResult with the total PSI, a configurable risk label, and a
           per-bin breakdown table for the UI.
WHO CALLS IT: graph/input_agent.py, pages/psi_analyzer.py, pages/drift_monitor.py.
WHAT IT CALLS: mathematics/probability.safe_divide.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from mathematics.probability import DEFAULT_EPSILON

# Configurable rules of thumb (spec section 16) -- NOT universal scientific law.
DEFAULT_PSI_THRESHOLDS = {"low_max": 0.10, "moderate_max": 0.25}


@dataclass
class PSIBinDetail:
    bin_label: str
    reference_count: float
    current_count: float
    reference_pct: float
    current_pct: float
    difference: float
    ratio: float
    log_ratio: float
    psi_contribution: float


@dataclass
class PSIResult:
    psi: float
    risk_level: str
    bins: list[PSIBinDetail] = field(default_factory=list)
    epsilon: float = DEFAULT_EPSILON


def classify_psi(psi: float, thresholds: dict | None = None) -> str:
    t = thresholds or DEFAULT_PSI_THRESHOLDS
    if psi < t["low_max"]:
        return "Low shift"
    if psi < t["moderate_max"]:
        return "Moderate shift"
    return "Significant shift"


def _normalize(counts: np.ndarray, epsilon: float) -> np.ndarray:
    total = counts.sum()
    if total <= 0:
        raise ValueError("counts must sum to a positive value")
    return np.maximum(counts / total, epsilon)


def calculate_psi_from_counts(
    reference_counts: Sequence[float],
    current_counts: Sequence[float],
    bin_labels: Sequence[str] | None = None,
    epsilon: float = DEFAULT_EPSILON,
    thresholds: dict | None = None,
) -> PSIResult:
    """PSI from two aligned sequences of raw bin counts."""
    ref = np.asarray(reference_counts, dtype=np.float64)
    cur = np.asarray(current_counts, dtype=np.float64)
    if ref.size == 0 or cur.size == 0:
        raise ValueError("reference_counts and current_counts must not be empty")
    if ref.shape != cur.shape:
        raise ValueError(f"reference_counts and current_counts must be the same length ({ref.shape[0]} != {cur.shape[0]})")
    if (ref < 0).any() or (cur < 0).any():
        raise ValueError("counts must be non-negative")
    if np.isnan(ref).any() or np.isnan(cur).any() or np.isinf(ref).any() or np.isinf(cur).any():
        raise ValueError("counts must not contain NaN or infinite values")

    ref_pct = _normalize(ref, epsilon)
    cur_pct = _normalize(cur, epsilon)
    labels = list(bin_labels) if bin_labels is not None else [f"bin_{i}" for i in range(len(ref))]

    bins: list[PSIBinDetail] = []
    total_psi = 0.0
    for i in range(len(ref)):
        r_pct, c_pct = float(ref_pct[i]), float(cur_pct[i])
        diff = c_pct - r_pct
        ratio = c_pct / r_pct
        log_ratio = float(np.log(ratio))
        contribution = diff * log_ratio
        total_psi += contribution
        bins.append(PSIBinDetail(
            bin_label=labels[i], reference_count=float(ref[i]), current_count=float(cur[i]),
            reference_pct=r_pct, current_pct=c_pct, difference=diff, ratio=ratio,
            log_ratio=log_ratio, psi_contribution=contribution,
        ))

    return PSIResult(psi=float(total_psi), risk_level=classify_psi(total_psi, thresholds), bins=bins, epsilon=epsilon)


def calculate_psi_categorical(
    reference_categories: Sequence[str],
    current_categories: Sequence[str],
    epsilon: float = DEFAULT_EPSILON,
    thresholds: dict | None = None,
) -> PSIResult:
    """PSI directly from two lists of raw category labels (e.g. the
    `category` column of reference.csv vs. current.csv)."""
    if len(reference_categories) == 0 or len(current_categories) == 0:
        raise ValueError("reference_categories and current_categories must not be empty")
    all_categories = sorted(set(reference_categories) | set(current_categories))
    ref_counts = [list(reference_categories).count(c) for c in all_categories]
    cur_counts = [list(current_categories).count(c) for c in all_categories]
    return calculate_psi_from_counts(ref_counts, cur_counts, bin_labels=all_categories, epsilon=epsilon, thresholds=thresholds)


def calculate_psi_continuous(
    reference_values: Sequence[float],
    current_values: Sequence[float],
    n_bins: int = 10,
    epsilon: float = DEFAULT_EPSILON,
    thresholds: dict | None = None,
) -> PSIResult:
    """PSI for a continuous numeric column: bin edges are derived from the
    reference sample, then both samples are histogrammed onto those edges."""
    ref = np.asarray(reference_values, dtype=np.float64)
    cur = np.asarray(current_values, dtype=np.float64)
    if ref.size == 0 or cur.size == 0:
        raise ValueError("reference_values and current_values must not be empty")

    lo, hi = float(ref.min()), float(ref.max())
    if lo == hi:
        lo, hi = lo - 0.5, hi + 0.5
    edges = np.linspace(lo, hi, n_bins + 1)
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    labels = [f"[{edges[i]:.2f}, {edges[i+1]:.2f})" for i in range(len(edges) - 1)]
    return calculate_psi_from_counts(ref_counts.astype(float), cur_counts.astype(float), bin_labels=labels, epsilon=epsilon, thresholds=thresholds)
