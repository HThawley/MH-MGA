import pytest
import numpy as np

from mga.commons.types import npint, npfloat
from mga.problem_definition import OptimizationProblem
from mga.mhmga import MGAProblem
import mga.population as pp


def _sphere_maximize(points):
    return (2.0 - np.sum(points**2, axis=1)).astype(npfloat)


def _sphere_minimize(points):
    return np.sum(points**2, axis=1).astype(npfloat)


@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def mock_problem():
    """Provides a simple vectorized maximization OptimizationProblem."""
    return OptimizationProblem(
        objective=_sphere_maximize,
        bounds=(np.zeros(3, dtype=npfloat), np.ones(3, dtype=npfloat)),
        maximize=True,
        vectorized=True,
        constraints=False,
    )


@pytest.fixture
def min_problem():
    """Provides a simple vectorized minimization OptimizationProblem."""
    return OptimizationProblem(
        objective=_sphere_minimize,
        bounds=(np.zeros(3, dtype=npfloat), np.ones(3, dtype=npfloat)),
        maximize=False,
        vectorized=True,
        constraints=False,
    )


@pytest.fixture
def mga_instance(mock_problem):
    """Provides a fresh seeded MGAProblem instance for each test."""
    return MGAProblem(problem=mock_problem, random_seed=42)


@pytest.fixture
def population_instance(mock_problem, rng):
    """Provides an initialized Population instance with 1 optimum + 1 diversity niche."""
    pop = pp.Population(
        num_niches=2,
        pop_size=5,
        ndim=mock_problem.ndim,
        stable_sort=True,
        rng=rng,
        include_obj_in_fitness=False,
        niche_types=np.array([0, 2], dtype=npint),
        niche_target_dims=np.array([-1, -1], dtype=npint),
        niche_is_min=np.array([False, False], dtype=np.bool_),
    )
    pp.load_problem_to_population(pop, mock_problem)
    pop.update_settings(
        include_obj_in_fitness=False,
        fitness_method=2,
        space_scaler=np.ones((1, mock_problem.ndim), dtype=npfloat),
        objective_scaler=1.0,
    )
    pop.update_hyperparameters(
        champ_count=1,
        elite_count=1,
        tourn_count=3,
        tourn_size=2,
        mutation_prob=np.array([0.3, 0.3], dtype=npfloat),
        mutation_sigma=np.array([0.05, 0.05], dtype=npfloat),
        mutation_alpha=0.0,
        crossover_prob=np.array([0.4, 0.4], dtype=npfloat),
        niche_elitism=True,
        noptimal_rel=0.1,
        noptimal_abs=0.0,
        violation_factor=1.0,
        mutation_scaler=np.ones(mock_problem.ndim, dtype=npfloat),
        extrema_epsilon_rel=1e-3,
        extrema_epsilon_abs=1e-6,
    )
    pop.resize(parent_size=5)
    return pop
