"""
FILE:      tests/test_statistics.py
PURPOSE:   Unit tests for mathematics/statistics.py -- mean, median, mode,
           range, variance, standard deviation, and its edge cases.
"""
import pytest

from mathematics.statistics import calculate_statistics


def test_worked_example_from_spec():
    # [10, 20, 30] -> mean=20, median=20, range=20
    result = calculate_statistics([10, 20, 30])
    assert result.mean == pytest.approx(20.0)
    assert result.median == pytest.approx(20.0)
    assert result.value_range == pytest.approx(20.0)
    assert result.minimum == pytest.approx(10.0)
    assert result.maximum == pytest.approx(30.0)
    assert result.n == 3
    assert len(result.steps) == 7


def test_variance_and_std_dev_known_values():
    # [2, 4, 4, 4, 5, 5, 7, 9] -> population variance = 4, std_dev = 2
    result = calculate_statistics([2, 4, 4, 4, 5, 5, 7, 9])
    assert result.variance == pytest.approx(4.0)
    assert result.std_dev == pytest.approx(2.0)


def test_mode_with_clear_winner():
    result = calculate_statistics([1, 2, 2, 2, 3])
    assert result.mode == pytest.approx(2.0)


def test_mode_tie_returns_smallest_value_deterministically():
    # 1 and 2 are tied for most-frequent -> smallest (1) is returned.
    result = calculate_statistics([1, 1, 2, 2, 3])
    assert result.mode == pytest.approx(1.0)


def test_single_value_statistics():
    result = calculate_statistics([42.0])
    assert result.mean == result.median == result.mode == 42.0
    assert result.variance == 0.0
    assert result.std_dev == 0.0
    assert result.value_range == 0.0


def test_rejects_empty_list():
    with pytest.raises(ValueError):
        calculate_statistics([])


def test_rejects_nan_and_infinite_values():
    with pytest.raises(ValueError):
        calculate_statistics([1.0, float("nan"), 3.0])
    with pytest.raises(ValueError):
        calculate_statistics([1.0, float("inf"), 3.0])


def test_negative_values_are_handled_correctly():
    result = calculate_statistics([-10, -5, 0, 5, 10])
    assert result.mean == pytest.approx(0.0)
    assert result.median == pytest.approx(0.0)
    assert result.value_range == pytest.approx(20.0)
