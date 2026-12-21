"""
FILE:      tests/test_cosine.py
PURPOSE:   Unit tests for mathematics/cosine.py -- cosine similarity and
           its pairwise matrix form.
"""
import numpy as np
import pytest

from mathematics.cosine import cosine_similarity, cosine_similarity_matrix


def test_identical_vectors_have_similarity_one():
    assert cosine_similarity([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)


def test_opposite_vectors_have_similarity_negative_one():
    assert cosine_similarity([1, 0], [-1, 0]) == pytest.approx(-1.0)


def test_orthogonal_vectors_have_similarity_zero():
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)


def test_normalized_vectors_dot_product_equals_cosine_similarity():
    a = np.array([3.0, 4.0])
    b = np.array([1.0, 0.0])
    a_norm = a / np.linalg.norm(a)
    b_norm = b / np.linalg.norm(b)
    assert cosine_similarity(a_norm, b_norm) == pytest.approx(float(np.dot(a_norm, b_norm)))


def test_similarity_is_invariant_to_positive_scaling():
    a = [1, 2, 3]
    b = [4, 5, 6]
    sim_original = cosine_similarity(a, b)
    sim_scaled = cosine_similarity(np.array(a) * 10.0, b)
    assert sim_original == pytest.approx(sim_scaled)


def test_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        cosine_similarity([1, 2], [1, 2, 3])


def test_rejects_zero_vector():
    with pytest.raises(ValueError):
        cosine_similarity([0, 0, 0], [1, 2, 3])


def test_rejects_empty_vectors():
    with pytest.raises(ValueError):
        cosine_similarity([], [])


def test_rejects_nan_values():
    with pytest.raises(ValueError):
        cosine_similarity([1, float("nan")], [1, 2])


def test_similarity_matrix_shape_and_diagonal():
    a = [[1, 0], [0, 1]]
    matrix = cosine_similarity_matrix(a, a)
    assert matrix.shape == (2, 2)
    assert matrix[0, 0] == pytest.approx(1.0)
    assert matrix[1, 1] == pytest.approx(1.0)
    assert matrix[0, 1] == pytest.approx(0.0)
