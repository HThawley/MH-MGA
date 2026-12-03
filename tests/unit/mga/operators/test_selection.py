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


def test_stabilize_sort(objective, rng):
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
def test_selection_local(objective, rng, maximize, stable):
    champ_count, elite_count, tourn_count = 2, 5, 8
    out = np.empty(champ_count + elite_count + tourn_count, dtype=npintp)
    sl.selection(out, objective, maximize, champ_count, elite_count, tourn_count, 3, len(objective), rng, stable)

    expected_best = 9.0 if maximize else 0.0
    assert np.all(objective[out[:champ_count]] == expected_best)
    assert np.all(objective[out[champ_count:champ_count + elite_count]] == expected_best)
    assert np.all((out >= 0) & (out < len(objective)))


@pytest.mark.parametrize("maximize", [True, False])
def test_selection_with_fallback_prefers_noptimal_fitness(fitness, is_noptimal, objective, rng, maximize):
    champ_count, elite_count, tourn_count = 1, 4, 5
    out = np.empty(champ_count + elite_count + tourn_count, dtype=npintp)
    sl.selection_with_fallback(
        out, fitness, is_noptimal, objective, maximize, True, 0.0, 0.0,
        champ_count, elite_count, tourn_count, 3, len(objective), rng, True,
    )
    assert is_noptimal[out[0]]
    assert fitness[out[0]] == fitness[is_noptimal].max()
    assert is_noptimal[out[1:1 + elite_count]].all()


def test_selection_with_fallback_falls_back_when_no_noptimal(fitness, objective, rng):
    no_nopt = np.zeros(len(objective), dtype=np.bool_)
    out = np.empty(6, dtype=npintp)
    sl.selection_with_fallback(
        out, fitness, no_nopt, objective, False, True, 0.0, 0.0,
        1, 2, 3, 2, len(objective), rng, True,
    )
    assert objective[out[0]] == objective.min()


def test_selection_global_cost_deduplicates_elites(rng):
    # 2 niches x 5 individuals = 10 total; first 3 individuals are identical clones with best cost
    flat_obj = np.array([1.0, 1.0, 1.0, 2.0, 3.0, 1.5, 2.5, 3.5, 4.0, 5.0], dtype=npfloat)
    flat_pts = np.array(
        [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.2, 0.0], [0.4, 0.0],
         [0.1, 0.0], [0.3, 0.0], [0.5, 0.0], [0.6, 0.0], [0.7, 0.0]],
        dtype=npfloat,
    )
    out = np.empty(5, dtype=npintp)
    sl.selection_global_cost(out, flat_obj, flat_pts, 0, 5, False, 1, 3, 1, 2, rng, True)

    assert out[0] == 0
    # Top 3 unique elites should pick idx 0 (cost 1.0), idx 5 (cost 1.5), idx 3 (cost 2.0) - skipping clones 1 & 2
    assert list(out[1:4]) == [0, 5, 3]
    # Local tournament index must be within niche 0 [0, 5)
    assert 0 <= out[4] < 5


def test_selection_global_extrema_and_fallback(rng):
    # 2 niches x 4 individuals = 8 total
    flat_dim = np.array([0.5, 0.4, 0.3, 0.1, 0.6, 0.2, 0.7, 0.8], dtype=npfloat)
    flat_nopt = np.array([True, True, True, True, False, True, False, False], dtype=np.bool_)
    flat_feas = np.ones(8, dtype=np.bool_)
    flat_obj = np.array([10.0, 10.5, 10.8, 11.0, 15.0, 10.9, 14.0, 16.0], dtype=npfloat)
    flat_pts = flat_dim.reshape(-1, 1)

    out = np.empty(5, dtype=npintp)
    sl.selection_global_extrema(
        out, flat_dim, flat_nopt, flat_feas, flat_obj, flat_pts,
        npfloat(12.0), 4, 4, False, False, 0.0, 0.0,
        1, 2, 2, 2, rng, True,
    )
    # Minimizing dim_k with eps=0: global champ is idx 3 (dim=0.1), top 2 elites are [3, 5] (dims 0.1, 0.2)
    assert out[0] == 3
    assert list(out[1:3]) == [3, 5]
    # Local tournament indices must belong to niche 1 [4, 8)
    assert np.all((out[3:] >= 4) & (out[3:] < 8))
