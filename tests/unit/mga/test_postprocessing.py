import pytest
import numpy as np

from mga.commons.types import npfloat
from mga.postprocessing.selection import project_space, get_diverse_indices


def test_project_space_modes():
    pts = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=npfloat)
    assert np.array_equal(project_space(pts, None), pts)

    # 1D scaling
    scaled_1d = project_space(pts, np.array([2.0, 0.5]))
    assert np.allclose(scaled_1d, [[2.0, 1.0], [6.0, 2.0]])

    # 2D projection
    proj = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
    scaled_2d = project_space(pts, proj)
    assert np.allclose(scaled_2d, pts @ proj)


@pytest.mark.parametrize("strategy,method", [
    ("max-min", "l2"),
    ("max-min", "l1"),
    ("max-min", "angular"),
    ("vesa", "l2"),
])
def test_get_diverse_indices_strategies(strategy, method):
    # Anchor at origin plus corners of unit square and interior points
    pts = np.array(
        [
            [0.0, 0.0],
            [0.1, 0.1],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [0.5, 0.5],
        ],
        dtype=npfloat,
    )
    indices = get_diverse_indices(pts, n=4, strategy=strategy, fitness_method=method)
    assert indices.shape == (4,)
    assert indices[0] == 0  # anchor always selected first
    assert len(set(indices.tolist())) == 4  # all distinct


def test_get_diverse_indices_edge_and_invalid():
    pts = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=npfloat)
    assert np.array_equal(get_diverse_indices(pts, n=1), [0])
    assert len(get_diverse_indices(pts, n=10)) == 2

    with pytest.raises(ValueError):
        get_diverse_indices(pts, n=2, strategy="unknown")
    with pytest.raises(ValueError):
        get_diverse_indices(pts, n=2, strategy="max-min", fitness_method=99)
