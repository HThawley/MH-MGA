import pytest
import numpy as np

from mga.commons.types import npint, npfloat
from mga.problem_definition import OptimizationProblem
import mga.population as pp


def test_population_init_shapes_and_dtypes(population_instance):
    pop = population_instance
    num_niches, pop_size, ndim = 2, 5, 3

    assert pop.num_niches == num_niches
    assert pop.pop_size == pop_size
    assert pop.ndim == ndim
    assert pop.scaled_ndim == ndim

    assert pop.points.shape == (num_niches, pop_size, ndim)
    assert pop.scaled_points.shape == (num_niches, pop_size, ndim)
    assert pop.raw_objectives.shape == (num_niches, pop_size)
    assert pop.violations.shape == (num_niches, pop_size)
    assert pop.penalized_objectives.shape == (num_niches, pop_size)
    assert pop.feasible_mask.shape == (num_niches, pop_size)
    assert pop.fitnesses.shape == (num_niches, pop_size)
    assert pop.noptimal_mask.shape == (num_niches, pop_size)
    assert pop.scaled_centroids.shape == (num_niches, ndim)
    assert pop.parents.shape == (num_niches, 5, ndim)
    assert pop.optima_points.shape == (num_niches, ndim)
    assert pop.optima_scaled_points.shape == (num_niches, ndim)

    assert pop.points.dtype == npfloat
    assert pop.scaled_points.dtype == npfloat
    assert pop.optima_scaled_points.dtype == npfloat


def test_initialize_population_modes(population_instance):
    pop = population_instance

    # Empty -> uniform random within bounds
    pop.initialize_population(np.empty([], dtype=npfloat))
    assert np.all(pop.points >= pop.lower_bounds)
    assert np.all(pop.points <= pop.upper_bounds)

    # 1D seed -> expanded via offspring generation
    seed_1d = np.array([0.5, 0.5, 0.5], dtype=npfloat)
    pop.initialize_population(seed_1d)
    assert pop.points.shape == (2, 5, 3)

    # 2D seed -> broadcast across niches
    seed_2d = np.linspace(0.1, 0.9, 15, dtype=npfloat).reshape(5, 3)
    pop.initialize_population(seed_2d)
    assert np.allclose(pop.points[0], seed_2d)
    assert np.allclose(pop.points[1], seed_2d)

    # 3D seed -> direct copy
    seed_3d = np.linspace(0.0, 1.0, 30, dtype=npfloat).reshape(2, 5, 3)
    pop.initialize_population(seed_3d)
    assert np.allclose(pop.points, seed_3d)

    # Invalid shapes raise ValueError
    with pytest.raises(ValueError):
        pop.initialize_population(np.zeros((2, 2), dtype=npfloat))
    with pytest.raises(ValueError):
        pop.initialize_population(np.zeros((1, 1, 1, 1), dtype=npfloat))


def test_apply_bounds_and_integrality(population_instance):
    pop = population_instance
    pop.integrality = np.array([False, True, False], dtype=np.bool_)
    pop.is_continuous_space = False

    pop.points[:] = np.array([-0.5, 0.4, 1.8], dtype=npfloat)
    pop._apply_integrality()
    pop._apply_bounds()

    assert np.allclose(pop.points[:, :, 0], 0.0)
    assert np.allclose(pop.points[:, :, 1], 0.0)
    assert np.allclose(pop.points[:, :, 2], 1.0)


def test_scale_points_and_rescale_bounds(population_instance):
    pop = population_instance
    pop.lower_bounds = np.array([-2.0, 0.0, 1.0], dtype=npfloat)
    pop.upper_bounds = np.array([2.0, 4.0, 3.0], dtype=npfloat)

    # 2D projection with negative weight
    proj = np.array([[1.0, -1.0], [0.5, 2.0], [0.0, 1.0]], dtype=npfloat)
    pop.update_settings(
        include_obj_in_fitness=True,
        fitness_method=2,
        space_scaler=proj,
        objective_scaler=0.1,
    )
    assert pop.scaled_ndim == 2
    assert pop.scaled_centroids.shape == (2, 3)
    assert np.allclose(pop.scaled_lower_bounds, [-2.0, -1.0])
    assert np.allclose(pop.scaled_upper_bounds, [4.0, 13.0])

    pop.points[:] = np.array([1.0, 2.0, 3.0], dtype=npfloat)
    pop._scale_points()
    assert np.allclose(pop.scaled_points, pop.points @ proj)


def test_evaluate_fitness_and_centroids(population_instance):
    pop = population_instance
    ndim = pop.ndim
    pop.points = np.array(
        [
            [x * np.ones(ndim) for x in range(5)],  # Centroid [2, 2, 2]
            [x * np.ones(ndim) for x in range(3, 8)],  # Centroid [5, 5, 5]
        ],
        dtype=npfloat,
    )
    pop._scale_points()
    pop.evaluate_fitness()

    assert np.allclose(pop.scaled_centroids[0], [2.0, 2.0, 2.0])
    assert np.allclose(pop.scaled_centroids[1], [5.0, 5.0, 5.0])

    for i in range(pop.num_niches):
        other = 1 - i
        for j in range(pop.pop_size):
            expected = np.linalg.norm(pop.scaled_points[i, j] - pop.scaled_centroids[other])
            assert np.isclose(pop.fitnesses[i, j], expected)


def test_resize_niches_pop_and_parents(population_instance):
    pop = population_instance
    pop.initialize_population(np.empty([], dtype=npfloat))

    # Resize pop_size up then down
    pop.raw_objectives[:] = np.arange(10, dtype=npfloat).reshape(2, 5)
    pop.penalized_objectives[:] = pop.raw_objectives
    pop.track_optima()
    pop.evaluate_fitness()

    pop.resize(pop_size=8)
    assert pop.pop_size == 8
    for attr in pop._POP_ARRAYS:
        assert getattr(pop, attr).shape[:2] == (2, 8)

    pop.champ_count, pop.elite_count, pop.tourn_count = 1, 1, 2
    pop.resize(pop_size=4)
    assert pop.pop_size == 4
    for attr in pop._POP_ARRAYS:
        assert getattr(pop, attr).shape[:2] == (2, 4)

    # Resize niches up (and reject shrinking)
    pop.resize(num_niches=4)
    assert pop.num_niches == 4
    for attr in pop._NICHE_ARRAYS:
        assert getattr(pop, attr).shape[0] == 4
    with pytest.raises(ValueError):
        pop.resize(num_niches=2)

    # Resize parent_size
    pop.resize(parent_size=7)
    assert pop.parent_size == 7
    assert pop.parents.shape == (4, 7, 3)
    assert pop.parent_indices.shape == (7,)


def test_add_extrema_and_diversity_niches(population_instance):
    pop = population_instance
    pop.initialize_population(np.empty([], dtype=npfloat))
    pop.raw_objectives[:] = np.linspace(1.0, 2.0, 10, dtype=npfloat).reshape(2, 5)
    pop.penalized_objectives[:] = pop.raw_objectives
    pop.track_optima()

    pop.add_extrema_niches(np.array([0, 1], dtype=npint), np.array([True, False], dtype=np.bool_))
    assert pop.num_niches == 4
    assert np.array_equal(pop.niche_types, [0, 2, 1, 1])
    assert np.array_equal(pop.niche_target_dims, [-1, -1, 0, 1])
    assert np.array_equal(pop.niche_is_min, [False, False, True, False])

    pop.add_diversity_niches(2)
    assert pop.num_niches == 6
    assert np.array_equal(pop.niche_types[4:], [2, 2])
    assert np.all(pop.points >= pop.lower_bounds)
    assert np.all(pop.points <= pop.upper_bounds)


@pytest.mark.parametrize("maximize", [True, False])
def test_track_global_optimum(population_instance, maximize):
    pop = population_instance
    pop.maximize = maximize
    pop._load_optimum(np.empty([], dtype=npfloat), -np.inf if maximize else np.inf, 0.0, 0.0)
    pop.initialize_population(np.empty([], dtype=npfloat))

    pop.raw_objectives[:] = 5.0
    pop.raw_objectives[1, 3] = 10.0 if maximize else 1.0
    pop.violations[:] = 0.0
    pop.penalized_objectives[:] = pop.raw_objectives
    pop.track_optima()

    assert np.isclose(pop.optima_raw_objectives[0], 10.0 if maximize else 1.0)
    assert np.allclose(pop.optima_points[0], pop.points[1, 3])
    assert bool(pop.optima_noptimal_mask[0]) is True


def test_track_extrema_niches_retains_valid_incumbent(rng):
    """Verifies _track_extrema_niches retains the best historical n-optimal extremum and resets when invalidated."""
    prob = OptimizationProblem(
        objective=lambda x: x[:, 0],
        bounds=(np.zeros(2), np.ones(2)),
        maximize=False,
        vectorized=True,
    )
    pop = pp.Population(
        num_niches=2,
        pop_size=3,
        ndim=2,
        stable_sort=True,
        rng=rng,
        include_obj_in_fitness=False,
        niche_types=np.array([0, 1], dtype=npint),
        niche_target_dims=np.array([-1, 0], dtype=npint),
        niche_is_min=np.array([False, True], dtype=np.bool_),
    )
    pp.load_problem_to_population(pop, prob)
    pop.update_settings(False, 2, np.ones((1, 2), dtype=npfloat), 1.0)
    pop.update_hyperparameters(
        champ_count=1, elite_count=1, tourn_count=1, tourn_size=2,
        mutation_prob=np.array([0.1, 0.1], dtype=npfloat),
        mutation_sigma=np.array([0.05, 0.05], dtype=npfloat),
        mutation_alpha=0.0,
        crossover_prob=np.array([0.0, 0.0], dtype=npfloat),
        niche_elitism=True,
        noptimal_rel=0.2, noptimal_abs=0.0,
        violation_factor=10.0,
        mutation_scaler=np.ones(2, dtype=npfloat),
    )
    pop._load_optimum(np.empty([], dtype=npfloat), np.inf, 0.0, 0.0)

    # Gen 1: true min x0 = 0.10 (obj = 11.0 <= threshold 12.0)
    pop.points[:] = np.array(
        [[[0.50, 0.5], [0.40, 0.5], [0.30, 0.5]], [[0.10, 0.5], [0.20, 0.5], [0.25, 0.5]]],
        dtype=npfloat,
    )
    pop._scale_points()
    pop.raw_objectives[:] = np.array([[10.0, 10.5, 10.8], [11.0, 10.9, 10.7]], dtype=npfloat)
    pop.violations[:] = 0.0
    pop.penalized_objectives[:] = pop.raw_objectives
    pop.track_optima()

    assert bool(pop.optima_noptimal_mask[1]) is True
    assert np.isclose(pop.optima_scaled_points[1, 0], 0.10)
    assert np.isclose(pop.extrema_scaled_points[1, 0], 0.10)

    # Gen 2: current pop has worse x0 (0.30..0.50), but incumbent (0.10, obj=11.0) is still within threshold 12.0
    pop.points[:] = np.array(
        [[[0.50, 0.5], [0.40, 0.5], [0.35, 0.5]], [[0.30, 0.5], [0.32, 0.5], [0.34, 0.5]]],
        dtype=npfloat,
    )
    pop._scale_points()
    pop.raw_objectives[:] = np.array([[10.0, 10.5, 10.8], [10.9, 10.8, 10.7]], dtype=npfloat)
    pop.violations[:] = 0.0
    pop.penalized_objectives[:] = pop.raw_objectives
    pop.track_optima()

    assert np.isclose(pop.optima_scaled_points[1, 0], 0.10)
    assert np.isclose(pop.extrema_scaled_points[1, 0], 0.10)


def _make_extrema_pop(maximize=False, is_min=True, pop_size=4):
    pop = pp.Population(
        num_niches=2,
        pop_size=pop_size,
        ndim=2,
        stable_sort=True,
        rng=np.random.default_rng(0),
        include_obj_in_fitness=False,
        niche_types=np.array([0, 1], dtype=npint),
        niche_target_dims=np.array([-1, 0], dtype=npint),
        niche_is_min=np.array([False, is_min], dtype=np.bool_),
    )
    pop.maximize = maximize
    pop.lower_bounds[:] = 0.0
    pop.upper_bounds[:] = 10.0
    pop.update_hyperparameters(
        champ_count=1,
        elite_count=1,
        tourn_count=1,
        tourn_size=2,
        mutation_prob=np.array([0.1, 0.1], dtype=npfloat),
        mutation_sigma=np.array([0.1, 0.1], dtype=npfloat),
        mutation_alpha=0.0,
        crossover_prob=np.array([0.5, 0.5], dtype=npfloat),
        niche_elitism=True,
        noptimal_rel=0.2,
        noptimal_abs=0.0,
        violation_factor=10.0,
        mutation_scaler=np.ones(2, dtype=npfloat),
    )
    pop._load_optimum(np.empty([], dtype=npfloat), -np.inf if maximize else np.inf, 0.0, 0.0)
    return pop


def test_pareto_knee_selection_and_guards():
    """Convex front picks knee; 2-point and concave fronts fall back to strict extremum."""
    # 1. Convex front: opt=(1.0, obj=10.0), threshold=12.0, ext=(0.0, obj=12.0), knee=(0.1, obj=10.2)
    pop = _make_extrema_pop(maximize=False, is_min=True, pop_size=3)
    pop.points[:] = np.array(
        [[[1.0, 0.0], [0.8, 0.0], [0.6, 0.0]], [[0.0, 0.0], [0.1, 0.0], [0.5, 0.0]]],
        dtype=npfloat,
    )
    pop._scale_points()
    pop.raw_objectives[:] = np.array([[10.0, 10.1, 10.15], [12.0, 10.2, 10.18]], dtype=npfloat)
    pop.violations[:] = 0.0
    pop.penalized_objectives[:] = pop.raw_objectives
    pop.track_optima()

    assert np.isclose(pop.extrema_scaled_points[1, 0], 0.0)
    assert np.isclose(pop.optima_scaled_points[1, 0], 0.1)

    # 2. Two-point front (only opt and strict ext): must fall back to strict extremum, not optimum
    pop2 = _make_extrema_pop(maximize=False, is_min=True, pop_size=2)
    pop2.points[:] = np.array([[[1.0, 0.0], [1.0, 0.0]], [[0.0, 0.0], [1.0, 0.0]]], dtype=npfloat)
    pop2._scale_points()
    pop2.raw_objectives[:] = np.array([[10.0, 10.0], [12.0, 10.0]], dtype=npfloat)
    pop2.violations[:] = 0.0
    pop2.penalized_objectives[:] = pop2.raw_objectives
    pop2.track_optima()

    assert np.isclose(pop2.extrema_scaled_points[1, 0], 0.0)
    assert np.isclose(pop2.optima_scaled_points[1, 0], 0.0)

    # 3. Concave front (interior point above chord: x_norm=0.5, c_norm=0.8 -> score=1.3 > 1.0): falls back to extremum
    pop3 = _make_extrema_pop(maximize=False, is_min=True, pop_size=3)
    pop3.points[:] = np.array(
        [[[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], [[0.0, 0.0], [0.5, 0.0], [1.0, 0.0]]],
        dtype=npfloat,
    )
    pop3._scale_points()
    pop3.raw_objectives[:] = np.array([[10.0, 10.0, 10.0], [12.0, 11.6, 10.0]], dtype=npfloat)
    pop3.violations[:] = 0.0
    pop3.penalized_objectives[:] = pop3.raw_objectives
    pop3.track_optima()

    assert np.isclose(pop3.extrema_scaled_points[1, 0], 0.0)
    assert np.isclose(pop3.optima_scaled_points[1, 0], 0.0)

    # 4. Maximize obj & dim_k: opt=(0.0, obj=10.0), threshold=8.0, ext=(1.0, obj=8.0), knee=(0.9, obj=9.8)
    pop4 = _make_extrema_pop(maximize=True, is_min=False, pop_size=3)
    pop4.points[:] = np.array(
        [[[0.0, 0.0], [0.2, 0.0], [0.4, 0.0]], [[1.0, 0.0], [0.9, 0.0], [0.5, 0.0]]],
        dtype=npfloat,
    )
    pop4._scale_points()
    pop4.raw_objectives[:] = np.array([[10.0, 9.9, 9.85], [8.0, 9.8, 9.82]], dtype=npfloat)
    pop4.violations[:] = 0.0
    pop4.penalized_objectives[:] = pop4.raw_objectives
    pop4.track_optima()

    assert np.isclose(pop4.extrema_scaled_points[1, 0], 1.0)
    assert np.isclose(pop4.optima_scaled_points[1, 0], 0.9)


def test_generate_offspring_and_elitism(population_instance):
    pop = population_instance
    pop._load_optimum(np.empty([], dtype=npfloat), -np.inf, 0.0, 0.0)
    pop.initialize_population(np.empty([], dtype=npfloat))
    pop.raw_objectives[:] = np.linspace(1.0, 2.0, 10, dtype=npfloat).reshape(2, 5)
    pop.penalized_objectives[:] = pop.raw_objectives
    pop.track_optima()
    pop.evaluate_fitness()

    pop.mutation_prob[:] = 0.0
    pop.crossover_prob[:] = 0.0
    pop.dither_probabilities()
    pop.select_parents()

    opt0 = pop.optima_points[0].copy()
    opt1 = pop.optima_points[1].copy()
    pop.generate_offspring()

    assert np.allclose(pop.points[0, 0], opt0)
    if pop.optima_noptimal_mask[1]:
        assert np.allclose(pop.points[1, 0], opt1)
    else:
        assert np.allclose(pop.points[1, 0], opt0)
