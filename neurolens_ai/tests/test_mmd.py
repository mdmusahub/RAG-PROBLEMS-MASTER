"""
FILE:      tests/test_mmd.py
PURPOSE:   Unit tests for mathematics/mmd.py -- the RBF-kernel MMD
           estimator, its median-heuristic bandwidth, drift classification,
           and edge cases.
"""
import numpy as np
import pytest

from mathematics.mmd import calculate_mmd, classify_mmd


def test_identical_distributions_have_mmd_near_zero():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(50, 4))
    result = calculate_mmd(x, x.copy())
    assert result.mmd == pytest.approx(0.0, abs=1e-6)
    assert result.drift_status == "NORMAL"


def test_well_separated_distributions_have_large_mmd():
    rng = np.random.default_rng(1)
    x = rng.normal(loc=0.0, size=(60, 4))
    y = rng.normal(loc=25.0, size=(60, 4))  # far away in every dimension
    result = calculate_mmd(x, y)
    assert result.mmd > 0.5
    assert result.drift_status == "CRITICAL"


def test_classify_mmd_thresholds():
    assert classify_mmd(0.01) == "NORMAL"
    assert classify_mmd(0.10) == "WARNING"
    assert classify_mmd(0.20) == "CRITICAL"


def test_mmd_squared_is_non_negative_and_consistent_with_sqrt():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(30, 3))
    y = rng.normal(loc=1.0, size=(30, 3))
    result = calculate_mmd(x, y)
    assert result.mmd_squared >= 0.0
    assert result.mmd == pytest.approx(np.sqrt(max(result.mmd_squared, 0.0)))


def test_gamma_defaults_to_positive_median_heuristic():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(20, 2))
    y = rng.normal(size=(20, 2))
    result = calculate_mmd(x, y)
    assert result.gamma > 0.0


def test_explicit_gamma_is_used_when_provided():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(15, 2))
    y = rng.normal(size=(15, 2))
    result = calculate_mmd(x, y, gamma=0.5)
    assert result.gamma == pytest.approx(0.5)


def test_rejects_mismatched_dimensions():
    with pytest.raises(ValueError):
        calculate_mmd(np.zeros((5, 3)), np.zeros((5, 4)))


def test_rejects_non_2d_input():
    with pytest.raises(ValueError):
        calculate_mmd(np.zeros(5), np.zeros(5))


def test_rejects_fewer_than_two_samples():
    with pytest.raises(ValueError):
        calculate_mmd(np.zeros((1, 3)), np.zeros((5, 3)))


def test_rejects_nan_values():
    x = np.zeros((5, 2))
    x[0, 0] = float("nan")
    with pytest.raises(ValueError):
        calculate_mmd(x, np.zeros((5, 2)))
