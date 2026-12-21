"""
FILE:      tests/test_euclidean.py
PURPOSE:   Unit tests for mathematics/euclidean.py -- Euclidean distance
           and its pairwise matrix form.
"""
import pytest

from mathematics.euclidean import euclidean_distance, euclidean_distance_matrix


def test_worked_example_from_spec():
    # A=[1,2], B=[4,6] -> distance = 5.0  (3-4-5 triangle)
    assert euclidean_distance([1, 2], [4, 6]) == pytest.approx(5.0)


def test_identical_vectors_have_zero_distance():
    assert euclidean_distance([1, 2, 3], [1, 2, 3]) == pytest.approx(0.0)


def test_distance_is_symmetric():
    a, b = [1, 2, 3], [4, 5, 6]
    assert euclidean_distance(a, b) == pytest.approx(euclidean_distance(b, a))


def test_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        euclidean_distance([1, 2], [1, 2, 3])


def test_rejects_empty_vectors():
    with pytest.raises(ValueError):
        euclidean_distance([], [])


def test_rejects_nan_values():
    with pytest.raises(ValueError):
        euclidean_distance([1, float("nan")], [1, 2])


def test_rejects_infinite_values():
    with pytest.raises(ValueError):
        euclidean_distance([1, float("inf")], [1, 2])


def test_distance_matrix_shape_and_values():
    a = [[0, 0], [3, 4]]
    b = [[0, 0]]
    matrix = euclidean_distance_matrix(a, b)
    assert matrix.shape == (2, 1)
    assert matrix[0, 0] == pytest.approx(0.0)
    assert matrix[1, 0] == pytest.approx(5.0)
