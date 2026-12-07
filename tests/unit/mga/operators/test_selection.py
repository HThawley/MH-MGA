import pytest
import numpy as np

from mga.commons.types import npintp, npfloat
from mga.operators import selection as sl


@pytest.fixture
def objective():
    return np.tile(np.arange(10, dtype=npfloat), 10)


@pytest.fixture
def fitness():
    return np.tile(np.arange(20, dtype=npfloat), 5)


@pytest.fixture
def is_noptimal():
    return np.repeat([False, True], 50)


def test_is_duplicate_point():
    p1 = np.array([1.0, 2.0, 3.0], dtype=npfloat)
    p2 = np.array([1.0 + 1e-7, 2.0, 3.0], dtype=npfloat)
    p3 = np.array([1.01, 2.0, 3.0], dtype=npfloat)

    assert sl.is_duplicate_point(p1, p2) is True
    assert sl.is_duplicate_point(p1, p3) is False


def test_stabilize_sort(objective):
    vals = objective.copy()
    indices = np.argsort(vals)
    sl._stabilize_sort(indices, vals)

    sorted_vals = vals[indices]
    assert np.all(sorted_vals[:-1] <= sorted_vals[1:])
    for v in range(10):
        block = indices[sorted_vals == v]
        assert np.all(block[:-1] < block[1:])


@pytest.mark.parametrize("maximize", [True, False])
@pytest.mark.parametrize("stable", [True, False])
def test_select_optimal_local(objective, rng, maximize, stable):
    champ_count, elite_count, tourn_count = 2, 5, 8
    out = np.empty(champ_count + elite_count + tourn_count, dtype=npintp)
    pts = np.arange(len(objective), dtype=npfloat).reshape(-1, 1)

    sl.select_optimal(
        out, objective, pts, 0, len(objective), maximize,
        champ_count, elite_count, tourn_count, 3, rng, stable, deduplicate=False,
    )

    expected_best = 9.0 if maximize else 0.0
    assert np.all(objective[out[:champ_count]] == expected_best)
    assert np.all(objective[out[champ_count:champ_count + elite_count]] == expected_best)
    assert np.all((out >= 0) & (out < len(objective)))


def test_select_optimal_global_deduplicates_elites(rng):
    # 2 niches x 5 individuals = 10 total; first 3 individuals are identical clones with best cost
    flat_obj = np.array([1.0, 1.0, 1.0, 2.0, 3.0, 1.5, 2.5, 3.5, 4.0, 5.0], dtype=npfloat)
    flat_pts = np.array(
        [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.2, 0.0], [0.4, 0.0],
         [0.1, 0.0], [0.3, 0.0], [0.5, 0.0], [0.6, 0.0], [0.7, 0.0]],
        dtype=npfloat,
    )
    out = np.empty(5, dtype=npintp)
    sl.select_optimal(out, flat_obj, flat_pts, 0, 5, False, 1, 3, 1, 2, rng, True, deduplicate=True)

    assert out[0] == 0
    # Top 3 unique elites: idx 0 (1.0), idx 5 (1.5), idx 3 (2.0) — skipping clones 1 & 2
    assert list(out[1:4]) == [0, 5, 3]
    assert 0 <= out[4] < 5


@pytest.mark.parametrize("maximize", [True, False])
def test_select_diverse_prefers_noptimal_fitness(fitness, is_noptimal, objective, rng, maximize):
    champ_count, elite_count, tourn_count = 1, 4, 5
    out = np.empty(champ_count + elite_count + tourn_count, dtype=npintp)
    sl.select_diverse(
        out, fitness, is_noptimal, objective, maximize,
        champ_count, elite_count, tourn_count, 3, rng, True,
    )
    assert is_noptimal[out[0]]
    assert fitness[out[0]] == fitness[is_noptimal].max()
    assert is_noptimal[out[1:1 + elite_count]].all()


def test_select_diverse_partial_and_full_fallback(rng):
    fitness = np.array([1.0, 5.0, 9.0, 2.0, 8.0], dtype=npfloat)
    obj = np.array([10.0, 12.0, 11.0, 15.0, 14.0], dtype=npfloat)

    # Partial n-optimal (2 n-optimal, 4 elites): keeps n-optimal (2, 0) + 2 best-cost non-nopt (1, 4)
    partial_nopt = np.array([True, False, True, False, False], dtype=np.bool_)
    out = np.empty(4, dtype=npintp)
    sl.select_diverse(out, fitness, partial_nopt, obj, False, 0, 4, 0, 2, rng, True)
    assert list(out[:2]) == [2, 0]
    assert list(out[2:]) == [1, 4]

    # Zero n-optimal: falls back entirely to objective
    no_nopt = np.zeros(5, dtype=np.bool_)
    out2 = np.empty(3, dtype=npintp)
    sl.select_diverse(out2, fitness, no_nopt, obj, False, 1, 2, 0, 2, rng, True)
    assert out2[0] == 0
    assert list(out2[1:3]) == [0, 2]


def test_pareto_extreme_order_prioritizes_front0_extreme_first():
    # Lower is better for both x_key and c_key:
    # Front 0: [0, 2, 3], Front 1 (dominated): [1, 4]
    x_key = np.array([0.10, 0.15, 0.20, 0.30, 0.25], dtype=npfloat)
    c_key = np.array([12.0, 13.0, 11.0, 10.0, 11.5], dtype=npfloat)

    order = sl._pareto_extreme_order(x_key, c_key, stable=True)
    assert list(order) == [0, 2, 3, 1, 4]


def test_select_extreme_pareto_and_local_tournament(rng):
    # 2 niches x 4 individuals = 8 total
    flat_dim = np.array([0.5, 0.4, 0.3, 0.1, 0.6, 0.2, 0.7, 0.8], dtype=npfloat)
    flat_nopt = np.array([True, True, True, True, False, True, False, False], dtype=np.bool_)
    flat_feas = np.ones(8, dtype=np.bool_)
    flat_obj = np.array([10.0, 10.5, 10.8, 11.0, 15.0, 10.9, 14.0, 16.0], dtype=npfloat)
    flat_pts = flat_dim.reshape(-1, 1)

    out = np.empty(5, dtype=npintp)
    sl.select_extreme(
        out, flat_dim, flat_nopt, flat_feas, flat_obj, flat_pts,
        npfloat(12.0), 4, 4, False, False,
        1, 2, 2, 2, rng, True,
    )
    assert out[0] == 3
    assert list(out[1:3]) == [3, 5]
    assert np.all((out[3:] >= 4) & (out[3:] < 8))


def test_select_extreme_avoids_dominated_points(rng):
    # Front 0: idx 0 (0.10, 12.0), idx 2 (0.14, 11.0), idx 3 (0.20, 10.0); idx 1 (0.12, 12.5) is dominated
    flat_dim = np.array([0.10, 0.12, 0.14, 0.20], dtype=npfloat)
    flat_nopt = np.ones(4, dtype=np.bool_)
    flat_feas = np.ones(4, dtype=np.bool_)
    flat_obj = np.array([12.0, 12.5, 11.0, 10.0], dtype=npfloat)
    flat_pts = flat_dim.reshape(-1, 1)

    out = np.empty(4, dtype=npintp)
    sl.select_extreme(
        out, flat_dim, flat_nopt, flat_feas, flat_obj, flat_pts,
        npfloat(13.0), 0, 4, False, False,
        1, 3, 0, 2, rng, True,
    )
    assert out[0] == 0
    assert list(out[1:4]) == [0, 2, 3]
