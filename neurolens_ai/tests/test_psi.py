"""
FILE:      tests/test_psi.py
PURPOSE:   Unit tests for mathematics/psi.py -- PSI from counts, from raw
           categorical labels, and from continuous values, plus its
           risk-band classification and edge cases.
"""
import pytest

from mathematics.psi import (
    calculate_psi_categorical,
    calculate_psi_continuous,
    calculate_psi_from_counts,
    classify_psi,
)


def test_identical_distributions_have_psi_near_zero():
    result = calculate_psi_from_counts([50, 50], [50, 50])
    assert result.psi == pytest.approx(0.0, abs=1e-9)
    assert result.risk_level == "Low shift"


def test_significant_shift_is_classified_correctly():
    # All mass moves from bin 0 to bin 1 -- a large, real shift.
    result = calculate_psi_from_counts([100, 0], [0, 100])
    assert result.psi > 0.25
    assert result.risk_level == "Significant shift"


def test_classify_psi_thresholds():
    assert classify_psi(0.05) == "Low shift"
    assert classify_psi(0.15) == "Moderate shift"
    assert classify_psi(0.30) == "Significant shift"


def test_classify_psi_respects_custom_thresholds():
    custom = {"low_max": 0.5, "moderate_max": 0.9}
    assert classify_psi(0.6, custom) == "Moderate shift"


def test_psi_categorical_matches_manual_counts():
    ref = ["a", "a", "b", "b", "c"]
    cur = ["a", "b", "b", "c", "c"]
    result = calculate_psi_categorical(ref, cur)
    # 3 bins (a, b, c) each present in both -- should compute without error
    # and produce a positive PSI since the mix changed.
    assert len(result.bins) == 3
    assert result.psi > 0.0


def test_psi_categorical_rejects_empty_lists():
    with pytest.raises(ValueError):
        calculate_psi_categorical([], ["a"])
    with pytest.raises(ValueError):
        calculate_psi_categorical(["a"], [])


def test_psi_from_counts_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        calculate_psi_from_counts([1, 2], [1, 2, 3])


def test_psi_from_counts_rejects_negative_counts():
    with pytest.raises(ValueError):
        calculate_psi_from_counts([-1, 2], [1, 2])


def test_psi_from_counts_rejects_all_zero_counts():
    with pytest.raises(ValueError):
        calculate_psi_from_counts([0, 0], [1, 2])


def test_psi_continuous_bins_numeric_data():
    reference_values = list(range(100))          # 0..99
    current_values = [v + 50 for v in range(100)]  # 50..149, a real shift
    result = calculate_psi_continuous(reference_values, current_values, n_bins=10)
    assert result.psi > 0.0
    assert len(result.bins) == 10


def test_psi_continuous_handles_constant_reference_values():
    # lo == hi in the reference sample -- must not divide by zero when
    # building bin edges.
    result = calculate_psi_continuous([5.0] * 10, [5.0, 6.0, 7.0], n_bins=5)
    assert result.psi >= 0.0
