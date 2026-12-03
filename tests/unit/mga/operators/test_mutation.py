import pytest
import numpy as np

from mga.operators import mutation as mt


def estimate_bool_mutation_rate(sigma):
    from scipy.stats import norm
    from scipy.integrate import quad

    integral_result, _ = quad(lambda u, s: 1 - norm.cdf(u / s), 0, 1, args=(sigma,))
    return 2 * integral_result


@pytest.fixture
def integrality():
    return np.array([False, True, True])


@pytest.fixture
def bool_mask():
    return np.array([False, False, True])


@pytest.fixture
def mixed_dtype_points(rng):
    return np.dstack(
        (rng.uniform(0, 10, 5000), rng.integers(0, 100, 5000), (rng.uniform(0, 1, 5000) > 0.75).astype(float))
    )


@pytest.mark.parametrize("sigma", [0.0, 0.001, 0.1, 1.0])
def test_mutate_float_normal(rng, sigma):
    result = np.array([mt._mutate_float_normal(0.0, sigma, rng) for _ in range(5_000)])
    if sigma == 0.0:
        assert np.all(result == 0.0)
    else:
        assert abs(1.0 - np.std(result) / sigma) < 0.06


@pytest.mark.parametrize("sigma", [0.0, 0.1, 5.0])
def test_mutate_int_normal(rng, sigma):
    result = np.array([mt._mutate_int_normal(0.0, sigma, rng) for _ in range(5_000)])
    if sigma == 0.0:
        assert np.all(result == 0.0)
    elif sigma <= 0.5:
        assert (result != 0.0).sum() <= 2
    else:
        assert abs(1.0 - np.std(result) / sigma) < 0.06
    assert np.all(result % 1 == 0.0)


@pytest.mark.parametrize("sigma", [0.0, 0.1, 5.0])
def test_mutate_bool(rng, sigma):
    result = np.array([mt._mutate_bool(0.0, sigma, rng) for _ in range(5_000)])
    mut_rate = (result == 1.0).sum() / 5_000
    if sigma == 0.0:
        assert mut_rate == 0.0
    else:
        theoretical = estimate_bool_mutation_rate(sigma)
        assert abs(1.0 - theoretical / mut_rate) < 0.1


@pytest.mark.parametrize("mut_prob", [0.0, 0.25, 0.5, 1.0])
def test_mutate_gaussian_population_float_prob(rng, mut_prob):
    population = np.zeros((1, 5_000, 1), dtype=float)
    mt.mutate_gaussian_population_float(population, np.array([100.0]), mut_prob, rng)
    mut_rate = 1.0 - (np.isclose(population, 0.0).sum() / population.size)
    if mut_prob == 0.0:
        assert mut_rate == 0.0
    else:
        assert abs(1.0 - mut_rate / mut_prob) < 0.06


def test_mutate_gaussian_population_mixed_conserves_types(mixed_dtype_points, integrality, bool_mask, rng):
    pts = mixed_dtype_points.copy()
    mt.mutate_gaussian_population_mixed(pts, np.full(3, 5.0), 1.0, rng, integrality, bool_mask)

    assert np.isin(pts[:, :, 2], (0.0, 1.0)).all()
    assert np.isclose(pts[:, :, 1] % 1.0, 0.0).all()
    assert not np.isclose(pts[:, :, 0] % 1.0, 0.0).all()


@pytest.mark.parametrize("alpha,expected_sign", [(5.0, 1), (-5.0, -1)])
def test_mutate_skew_population_float_direction(rng, alpha, expected_sign):
    population = np.zeros((1, 5_000, 1), dtype=float)
    mt.mutate_skew_population_float(population, np.array([1.0]), 1.0, alpha, rng)
    assert np.sign(np.mean(population)) == expected_sign
    assert abs(np.mean(population)) > 0.5


def test_mutate_skew_population_mixed_conserves_types(mixed_dtype_points, integrality, bool_mask, rng):
    pts = mixed_dtype_points.copy()
    mt.mutate_skew_population_mixed(pts, np.full(3, 5.0), 1.0, 3.0, rng, integrality, bool_mask)

    assert np.isin(pts[:, :, 2], (0.0, 1.0)).all()
    assert np.isclose(pts[:, :, 1] % 1.0, 0.0).all()
