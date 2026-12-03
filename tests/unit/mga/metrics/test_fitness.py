import pytest
import numpy as np

from mga.commons.types import npfloat
from mga.metrics import fitness as ft


@pytest.mark.parametrize("method,expected", [
    (2, [[9.0, 8.0], [9.0, 8.0], [np.sqrt(106), np.sqrt(89)]]),
    (1, [[9.0, 8.0], [9.0, 8.0], [14.0, 13.0]]),
])
def test_evaluate_fitness_distance(method, expected):
    """Tests L1 and L2 distance-to-nearest-other-centroid fitness."""
    points = np.array(
        [[[1.0, 0.0], [2.0, 0.0]], [[9.0, 0.0], [8.0, 0.0]], [[5.0, 9.0], [5.0, 8.0]]],
        dtype=npfloat,
    )
    centroids = np.array([[0.0, 0.0], [10.0, 0.0], [5.0, 10.0]], dtype=npfloat)
    raw_obj = np.zeros((3, 2), dtype=npfloat)
    actual = np.empty((3, 2), dtype=npfloat)

    ft.evaluate_fitness_distance(actual, points, centroids, raw_obj, npfloat(1.0), method, False)
    assert np.allclose(actual, np.array(expected, dtype=npfloat))


def test_evaluate_fitness_distance_with_objective():
    points = np.array([[[0.0, 0.0]], [[3.0, 0.0]]], dtype=npfloat)
    centroids = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 4.0]], dtype=npfloat)
    raw_obj = np.array([[0.0], [4.0]], dtype=npfloat)
    actual = np.empty((2, 1), dtype=npfloat)

    ft.evaluate_fitness_distance(actual, points, centroids, raw_obj, npfloat(1.0), 2, True)
    assert np.allclose(actual, np.array([[5.0], [5.0]], dtype=npfloat))


def test_evaluate_fitness_angular():
    """Tests angular separation fitness anchored at centroid 0."""
    # Anchor at [0, 0]; niche 1 along +x, niche 2 along +y -> orthogonal => 1 - cos(90) = 1.0
    points = np.array(
        [[[0.0, 0.0]], [[2.0, 0.0]], [[0.0, 2.0]]],
        dtype=npfloat,
    )
    centroids = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]], dtype=npfloat)
    raw_obj = np.zeros((3, 1), dtype=npfloat)
    actual = np.empty((3, 1), dtype=npfloat)

    ft.evaluate_fitness_angular(actual, points, centroids, raw_obj, npfloat(1.0), False)
    assert np.isclose(actual[1, 0], 1.0)
    assert np.isclose(actual[2, 0], 1.0)
