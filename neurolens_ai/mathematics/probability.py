"""
FILE:      mathematics/probability.py
PURPOSE:   Basic probability calculations (favorable/total outcomes) and the
           epsilon-smoothing helper shared by psi.py and perplexity.py.
INPUT:     Counts / lists of booleans or numeric values.
PROCESSING: Direct application of the classical probability formula
           P(E) = favourable_outcomes / total_outcomes.
OUTPUT:    A float probability plus a step-by-step breakdown dict so the
           Streamlit UI can show exactly how the number was derived.
WHO CALLS IT: graph/input_agent.py, pages/overview.py (illustrative example).
WHAT IT CALLS: nothing (leaf module).
"""
from __future__ import annotations

from dataclasses import dataclass

DEFAULT_EPSILON = 1e-4


@dataclass
class ProbabilityResult:
    favourable_outcomes: int
    total_outcomes: int
    probability: float
    percentage: float


def calculate_probability(favourable_outcomes: int, total_outcomes: int) -> ProbabilityResult:
    """P(E) = favourable_outcomes / total_outcomes.

    Example (from the spec):
        10 requests, 3 problematic -> P(problem) = 3/10 = 0.30 = 30%
    """
    if total_outcomes <= 0:
        raise ValueError("total_outcomes must be a positive integer")
    if favourable_outcomes < 0:
        raise ValueError("favourable_outcomes must not be negative")
    if favourable_outcomes > total_outcomes:
        raise ValueError("favourable_outcomes cannot exceed total_outcomes")

    probability = favourable_outcomes / total_outcomes
    return ProbabilityResult(
        favourable_outcomes=favourable_outcomes,
        total_outcomes=total_outcomes,
        probability=probability,
        percentage=probability * 100.0,
    )


def calculate_probability_from_boolean_series(flags: list[bool]) -> ProbabilityResult:
    """Convenience wrapper: probability that an item in `flags` is True,
    e.g. the fraction of tracked requests that were flagged/blocked."""
    if len(flags) == 0:
        raise ValueError("flags must not be empty")
    favourable = sum(1 for f in flags if f)
    return calculate_probability(favourable, len(flags))


def safe_divide(numerator: float, denominator: float, epsilon: float = DEFAULT_EPSILON) -> float:
    """Division that never raises ZeroDivisionError: the denominator is
    floored at `epsilon` in magnitude. Used by psi.py and mmd.py wherever a
    bin/category could have zero observed frequency."""
    if abs(denominator) < epsilon:
        denominator = epsilon if denominator >= 0 else -epsilon
    return numerator / denominator
