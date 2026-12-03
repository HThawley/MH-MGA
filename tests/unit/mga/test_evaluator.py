import pytest
import numpy as np

from mga.commons.types import npfloat
from mga import evaluator


@pytest.mark.parametrize("vectorized", [False, True])
@pytest.mark.parametrize("constraints", [False, True])
@pytest.mark.parametrize("return_scaled", [False, True])
def test_python_evaluator_all_modes(population_instance, vectorized, constraints, return_scaled):
    pop = population_instance
    pop.violation_factor = npfloat(10.0)
    pop.scaling_in_obj_func = return_scaled
    pop.points[:] = np.arange(pop.points.size, dtype=npfloat).reshape(pop.points.shape)

    def obj_fn(x, bias=0.0):
        if vectorized:
            raw = np.sum(x, axis=1) + bias
            viol = np.full(x.shape[0], 2.0, dtype=npfloat)
            sp = x * 2.0
        else:
            raw = float(np.sum(x)) + bias
            viol = 2.0
            sp = x * 2.0

        if constraints and return_scaled:
            return raw, viol, sp
        if constraints:
            return raw, viol
        if return_scaled:
            return raw, sp
        return raw

    ev = evaluator.construct(
        numba=False,
        vectorized=vectorized,
        constraints=constraints,
        return_scaled=return_scaled,
    )
    ev(pop, obj_fn, (), {"bias": 1.0})

    expected_raw = np.sum(pop.points, axis=2) + 1.0
    assert np.allclose(pop.raw_objectives, expected_raw)
    if constraints:
        assert np.allclose(pop.violations, 2.0)
        assert np.allclose(pop.penalized_objectives, expected_raw + 20.0)
    else:
        assert np.allclose(pop.penalized_objectives, expected_raw)
    if return_scaled:
        assert np.allclose(pop.scaled_points, pop.points * 2.0)
