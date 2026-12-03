import pytest
import numpy as np

from mga.operators import crossover as cx


class MockRng1:
    def __init__(self, n):
        self.retval = n

    def integers(self, lb, ub):
        return self.retval


class MockRng2:
    def __init__(self, n):
        self.calls = -1
        self.retval = n

    def integers(self, lb, ub):
        self.calls += 1
        return self.retval[self.calls]


@pytest.fixture
def point1():
    return np.array([0.10, 0.30, 0.50, 0.70, 0.90])


@pytest.fixture
def point2():
    return np.array([0.15, 0.35, 0.55, 0.75, 0.95])


@pytest.fixture
def large_population():
    return np.arange(20000).reshape(1, 10000, 2).astype(float)


@pytest.fixture
def points():
    return np.array(
        [
            [[0.15, 0.40, 0.65], [0.20, 0.45, 0.70], [0.25, 0.50, 0.75], [0.30, 0.55, 0.80], [0.35, 0.60, 0.85]],
            [[0.65, 0.15, 0.40], [0.70, 0.20, 0.45], [0.75, 0.25, 0.50], [0.80, 0.30, 0.55], [0.85, 0.35, 0.60]],
            [[0.40, 0.65, 0.15], [0.45, 0.70, 0.20], [0.50, 0.75, 0.25], [0.55, 0.80, 0.30], [0.60, 0.85, 0.35]],
        ]
    )


@pytest.fixture
def crossed_points(points, rng):
    pts = points.copy()
    cx.crossover_population(pts, 1.0, cx.cx_one_point, rng, 0)
    return pts


def test_crossover_maintains_shape_and_modifies_inplace(points, crossed_points):
    assert points.shape == crossed_points.shape
    assert not np.array_equal(crossed_points, points)


def test_coords_conserved_per_niche_and_column(points, crossed_points):
    for i in range(points.shape[0]):
        for k in range(points.shape[2]):
            org_counts = dict(zip(*np.unique(points[i, :, k], return_counts=True)))
            new_counts = dict(zip(*np.unique(crossed_points[i, :, k], return_counts=True)))
            assert org_counts == new_counts


@pytest.mark.parametrize("cx_prob", [0.0, 0.25, 0.5, 1.0])
def test_cx_prob(large_population, rng, cx_prob):
    lp = large_population.copy()
    cx.crossover_population(lp, cx_prob, cx.cx_one_point, rng, 0)
    lp = lp[:, lp[0, :, 0].argsort(), :]
    cx_rate = 1 - ((lp == large_population).all(axis=(0, 2)).sum() / large_population.shape[1])
    if cx_prob == 0.0:
        assert cx_rate == 0.0
    else:
        assert abs(1 - cx_rate / cx_prob) < 0.05


@pytest.mark.parametrize("idx", [1, 2, 3, 4])
def test_cx_one_point(point1, point2, idx):
    p1, p2 = point1.copy(), point2.copy()
    expected1, expected2 = point1.copy(), point2.copy()
    expected1[idx:] = point2[idx:]
    expected2[idx:] = point1[idx:]

    cx.cx_one_point(p1, p2, MockRng1(idx))
    assert np.array_equal(p1, expected1)
    assert np.array_equal(p2, expected2)


@pytest.mark.parametrize("pair", [(0, 1), (0, 2), (1, 3), (2, 4), (3, 4)])
def test_cx_two_point(point1, point2, pair):
    p1, p2 = point1.copy(), point2.copy()
    expected1, expected2 = point1.copy(), point2.copy()
    expected1[pair[0]:pair[1] + 1] = point2[pair[0]:pair[1] + 1]
    expected2[pair[0]:pair[1] + 1] = point1[pair[0]:pair[1] + 1]

    cx.cx_two_point(p1, p2, MockRng2(pair))
    assert np.array_equal(p1, expected1)
    assert np.array_equal(p2, expected2)
