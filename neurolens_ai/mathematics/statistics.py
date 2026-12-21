"""
FILE:      mathematics/statistics.py
PURPOSE:   Descriptive statistics (mean, median, mode, range, variance,
           standard deviation) with a step-by-step breakdown for teaching.
INPUT:     A list/array of numeric values.
PROCESSING: Direct NumPy/statistics-module computation; mode falls back to
           the smallest most-frequent value when there are ties.
OUTPUT:    A StatisticsResult dataclass with every intermediate value shown
           in the UI (spec section 13: "show intermediate calculations").
WHO CALLS IT: graph/input_agent.py, pages/overview.py, pages/drift_monitor.py.
WHAT IT CALLS: nothing (leaf module, only numpy + stdlib `statistics`).
"""
from __future__ import annotations

import statistics as pystats
from dataclasses import dataclass, field

import numpy as np


@dataclass
class StatisticsResult:
    n: int
    values: list[float]
    mean: float
    median: float
    mode: float
    variance: float          # population variance (ddof=0)
    std_dev: float           # population standard deviation
    minimum: float
    maximum: float
    value_range: float
    steps: list[str] = field(default_factory=list)


def calculate_statistics(values: list[float]) -> StatisticsResult:
    """Compute mean, median, mode, range, variance, and standard deviation.

    Example (from the spec): [10, 20, 30] -> mean=20, median=20, range=20.

    Raises:
        ValueError: if `values` is empty or contains non-finite numbers.
    """
    if len(values) == 0:
        raise ValueError("values must not be empty")
    arr = np.asarray(values, dtype=np.float64)
    if np.isnan(arr).any() or np.isinf(arr).any():
        raise ValueError("values must not contain NaN or infinite numbers")

    n = arr.size
    mean = float(np.mean(arr))
    median = float(np.median(arr))
    try:
        mode = float(pystats.mode(arr.tolist()))
    except pystats.StatisticsError:
        # Multiple equally-common modes: statistics.mode picks the first
        # encountered; multimode() returns all of them, we report the
        # smallest for a deterministic, reproducible result.
        mode = float(min(pystats.multimode(arr.tolist())))
    minimum = float(np.min(arr))
    maximum = float(np.max(arr))
    value_range = maximum - minimum
    variance = float(np.var(arr, ddof=0))
    std_dev = float(np.std(arr, ddof=0))

    steps = [
        f"n = {n} values: {arr.tolist()}",
        f"mean = sum(values) / n = {arr.sum():.4f} / {n} = {mean:.4f}",
        f"median = middle value of sorted(values) = {median:.4f}",
        f"mode = most frequent value = {mode:.4f}",
        f"range = max - min = {maximum:.4f} - {minimum:.4f} = {value_range:.4f}",
        f"variance = mean((x_i - mean)^2) = {variance:.4f}",
        f"std_dev = sqrt(variance) = sqrt({variance:.4f}) = {std_dev:.4f}",
    ]

    return StatisticsResult(
        n=n, values=arr.tolist(), mean=mean, median=median, mode=mode,
        variance=variance, std_dev=std_dev, minimum=minimum, maximum=maximum,
        value_range=value_range, steps=steps,
    )
