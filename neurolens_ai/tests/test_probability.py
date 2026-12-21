"""
FILE:      tests/test_probability.py
PURPOSE:   Unit tests for mathematics/probability.py -- the classical
           favourable/total probability formula, the boolean-series
           convenience wrapper, and the epsilon-floored safe_divide used
           throughout psi.py and mmd.py.
"""
import math

import pytest

from mathematics.probability import (
    DEFAULT_EPSILON,
    calculate_probability,
    calculate_probability_from_boolean_series,
    safe_divide,
)


def test_worked_example_from_spec():
    # 10 requests, 3 problematic -> P(problem) = 3/10 = 0.30 = 30%
    result = calculate_probability(3, 10)
    assert result.probability == pytest.approx(0.30)
    assert result.percentage == pytest.approx(30.0)
    assert result.favourable_outcomes == 3
    assert result.total_outcomes == 10


def test_probability_of_certainty_and_impossibility():
    assert calculate_probability(10, 10).probability == pytest.approx(1.0)
    assert calculate_probability(0, 10).probability == pytest.approx(0.0)


def test_probability_rejects_zero_or_negative_total():
    with pytest.raises(ValueError):
        calculate_probability(1, 0)
    with pytest.raises(ValueError):
        calculate_probability(1, -5)


def test_probability_rejects_negative_favourable():
    with pytest.raises(ValueError):
        calculate_probability(-1, 10)


def test_probability_rejects_favourable_greater_than_total():
    with pytest.raises(ValueError):
        calculate_probability(11, 10)


def test_probability_from_boolean_series():
    result = calculate_probability_from_boolean_series([True, False, True, True, False])
    assert result.favourable_outcomes == 3
    assert result.total_outcomes == 5
    assert result.probability == pytest.approx(0.6)


def test_probability_from_boolean_series_rejects_empty_list():
    with pytest.raises(ValueError):
        calculate_probability_from_boolean_series([])


def test_safe_divide_normal_case():
    assert safe_divide(10.0, 2.0) == pytest.approx(5.0)


def test_safe_divide_floors_zero_denominator_at_epsilon():
    # Would raise ZeroDivisionError with a plain division.
    result = safe_divide(1.0, 0.0)
    assert result == pytest.approx(1.0 / DEFAULT_EPSILON)
    assert math.isfinite(result)


def test_safe_divide_preserves_sign_of_near_zero_denominator():
    positive = safe_divide(1.0, 1e-10)
    negative = safe_divide(1.0, -1e-10)
    assert positive > 0
    assert negative < 0
