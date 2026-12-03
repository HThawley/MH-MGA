import pytest
import numpy as np
from numba import njit

from mga.problem_definition import OptimizationProblem
from mga.commons.types import npfloat


def dummy(x, *args, **kwargs):
    return 0.0


@njit
def jitted_dummy(x):
    return 0.0


bounds_1d = (np.zeros(1), np.ones(1))
bounds_2d = (np.zeros(2), np.ones(2))


def test_op_init_defaults():
    """OptimizationProblem initializes with expected attributes and defaults."""
    problem = OptimizationProblem(dummy, bounds_2d)
    assert problem.objective is dummy
    assert problem.objective_jitted is False
    assert problem.ndim == 2
    assert problem.scaled_ndim == 2
    assert problem.maximize is False
    assert problem.vectorized is False
    assert problem.constraints is False
    assert problem.return_scaled is False
    assert problem.fargs == ()
    assert problem.fkwargs == {}
    assert problem.lower_bounds.dtype == npfloat
    assert problem.upper_bounds.dtype == npfloat
    assert problem.integrality.shape == (2,)
    assert problem.booleanality.shape == (2,)
    assert not problem.integrality.any()
    assert not problem.booleanality.any()


def test_op_detects_jitted_objective():
    problem = OptimizationProblem(jitted_dummy, bounds_1d)
    assert problem.objective_jitted is True


@pytest.mark.parametrize("func", [1, None, "not_callable"])
def test_op_objective_invalid(func):
    with pytest.raises(TypeError):
        OptimizationProblem(func, bounds_1d)


@pytest.mark.parametrize(
    "bounds",
    [
        (np.zeros(2, dtype=int), np.ones(2, dtype=int)),
        (np.zeros(2, dtype=float), np.ones(2, dtype=float)),
        (np.zeros(2, dtype=int), np.ones(2, dtype=float)),
        bounds_1d,
    ],
)
def test_op_bounds_valid(bounds):
    lb, ub = bounds
    problem = OptimizationProblem(dummy, bounds)
    assert np.array_equal(problem.lower_bounds, lb)
    assert np.array_equal(problem.upper_bounds, ub)
    assert problem.lower_bounds.dtype == npfloat
    assert problem.upper_bounds.dtype == npfloat


@pytest.mark.parametrize(
    "bounds",
    [
        (np.zeros(2, dtype=int), np.ones(3, dtype=int)),  # mismatched length
        (np.zeros(2, dtype=str), np.ones(2, dtype=int)),  # non-numeric
        (np.zeros(2, dtype=bool), np.ones(2, dtype=int)),  # bool dtype
        (np.zeros(2), np.full(2, np.inf)),  # inf
        (np.zeros(2), np.full(2, np.nan)),  # nan
        (np.zeros(0), np.ones(0)),  # empty
        (np.ones(2), np.zeros(2)),  # lower > upper
        (np.zeros(2),),  # wrong tuple length
    ],
)
def test_op_bounds_invalid(bounds):
    with pytest.raises((ValueError, TypeError, AssertionError)):
        OptimizationProblem(dummy, bounds)


@pytest.mark.parametrize("kwarg", ["maximize", "vectorized", "constraints", "return_scaled"])
@pytest.mark.parametrize("value", [True, False, np.True_])
def test_op_bool_kwargs_valid(kwarg, value):
    prob = OptimizationProblem(dummy, bounds_1d, **{kwarg: value})
    assert bool(getattr(prob, kwarg)) == bool(value)


@pytest.mark.parametrize("kwarg", ["maximize", "vectorized", "constraints", "return_scaled"])
@pytest.mark.parametrize("value", [None, 1, 0.0, np.array([False])])
def test_op_bool_kwargs_invalid(kwarg, value):
    with pytest.raises(TypeError):
        OptimizationProblem(dummy, bounds_1d, **{kwarg: value})


def test_op_return_scaled_and_scaled_ndim():
    prob = OptimizationProblem(dummy, bounds_2d, return_scaled=True, scaled_ndim=5)
    assert prob.return_scaled is True
    assert prob.scaled_ndim == 5

    with pytest.raises(TypeError):
        OptimizationProblem(dummy, bounds_2d, return_scaled=True, scaled_ndim=2.5)


@pytest.mark.parametrize("value", [False, True, np.True_, None])
def test_op_integrality_scalar_or_none(value):
    prob = OptimizationProblem(dummy, bounds_2d, integrality=value)
    expected = False if value is None else bool(value)
    assert prob.integrality.shape == (2,)
    assert np.all(prob.integrality == expected)


def test_op_booleanality_inferred():
    bounds = (np.array([0.0, 0.0, 0.0]), np.array([1.0, 5.0, 1.0]))
    integrality = np.array([True, True, False])
    prob = OptimizationProblem(dummy, bounds, integrality=integrality)
    assert np.array_equal(prob.booleanality, np.array([True, False, False]))


def test_op_fargs_and_fkwargs_validation():
    prob = OptimizationProblem(dummy, bounds_1d, fargs=(1, 2), fkwargs={"a": 3})
    assert prob.fargs == (1, 2)
    assert prob.fkwargs == {"a": 3}

    with pytest.raises(TypeError):
        OptimizationProblem(dummy, bounds_1d, fargs=[1, 2])
    with pytest.raises(TypeError):
        OptimizationProblem(dummy, bounds_1d, fkwargs=[("a", 1)])
