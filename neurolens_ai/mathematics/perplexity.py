"""
FILE:      mathematics/perplexity.py
PURPOSE:   Sequence perplexity from token log-probabilities, and the
           logprob<->probability conversions used by the Logprob Analyzer.
INPUT:     A list of per-token probabilities (each in (0, 1]) or logprobs
           (each <= 0).
PROCESSING: logprob = ln(P); Perplexity = exp(-average(logprob)).
OUTPUT:    A PerplexityResult with the perplexity value, average logprob,
           and a predictability label.
WHO CALLS IT: graph/output_agent.py, pages/logprob_analyzer.py,
              pages/perplexity_analyzer.py.
WHAT IT CALLS: nothing (leaf module, only numpy + math).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

DEFAULT_PERPLEXITY_THRESHOLDS = {"low_max": 10.0, "medium_max": 50.0}


@dataclass
class TokenLogprob:
    token: str
    probability: float
    logprob: float


@dataclass
class PerplexityResult:
    perplexity: float
    avg_logprob: float
    n_tokens: int
    predictability: str  # "high" (low perplexity) | "medium" | "low" (high perplexity)


def probability_to_logprob(probability: float) -> float:
    """logprob = ln(P). Raises ValueError if P is not in (0, 1]."""
    if not (0.0 < probability <= 1.0):
        raise ValueError(f"probability must be in (0, 1], got {probability}")
    return math.log(probability)


def annotate_tokens(tokens: list[str], probabilities: list[float]) -> list[TokenLogprob]:
    if len(tokens) != len(probabilities):
        raise ValueError(f"tokens and probabilities must be the same length ({len(tokens)} != {len(probabilities)})")
    if len(tokens) == 0:
        raise ValueError("tokens must not be empty")
    return [TokenLogprob(token=t, probability=p, logprob=probability_to_logprob(p)) for t, p in zip(tokens, probabilities)]


def classify_predictability(perplexity: float, thresholds: dict | None = None) -> str:
    """Lower perplexity -> more predictable; higher -> less predictable.
    NOT a factual-correctness score (spec section 22)."""
    t = thresholds or DEFAULT_PERPLEXITY_THRESHOLDS
    if perplexity < t["low_max"]:
        return "high"
    if perplexity < t["medium_max"]:
        return "medium"
    return "low"


def calculate_perplexity(logprobs: list[float], thresholds: dict | None = None) -> PerplexityResult:
    """Perplexity = exp(-average(logprob)).

    Raises:
        ValueError: if `logprobs` is empty, contains NaN/Inf, or any value > 0.
    """
    arr = np.asarray(logprobs, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("logprobs must not be empty")
    if np.isnan(arr).any() or np.isinf(arr).any():
        raise ValueError("logprobs must not contain NaN/Inf")
    if (arr > 0).any():
        raise ValueError("logprobs must all be <= 0 (a valid ln(probability))")

    avg_logprob = float(np.mean(arr))
    perplexity = float(math.exp(-avg_logprob))
    return PerplexityResult(
        perplexity=perplexity, avg_logprob=avg_logprob, n_tokens=int(arr.size),
        predictability=classify_predictability(perplexity, thresholds),
    )


def calculate_perplexity_from_probabilities(probabilities: list[float], thresholds: dict | None = None) -> PerplexityResult:
    arr = np.asarray(probabilities, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("probabilities must not be empty")
    if (arr <= 0).any() or (arr > 1).any():
        raise ValueError("probabilities must all be in (0, 1]")
    return calculate_perplexity(np.log(arr).tolist(), thresholds)
