import os
import sys
import subprocess
import pytest


@pytest.mark.parametrize("use_32bit,expected_float", [("0", "float64"), ("1", "float32")])
def test_precision_env_flag(use_32bit, expected_float):
    """Verifies MGA_USE_32BIT sets precision across Problem, Population, and MGAProblem."""
    code = f"""
import numpy as np
from mga.commons.types import npfloat
from mga.problem_definition import OptimizationProblem
from mga.mhmga import MGAProblem

assert npfloat.__name__ == "{expected_float}", f"Got {{npfloat}}"
prob = OptimizationProblem(lambda x: np.sum(x**2, axis=1), (np.zeros(2), np.ones(2)), vectorized=True)
algo = MGAProblem(prob, random_seed=1)
algo.add_niches(extrema_dims="all", diversity=1)
algo.update_hyperparameters(max_iter=2, pop_size=8, noptimal_rel=0.1)
algo.step()
for arr in (
    prob.lower_bounds, prob.upper_bounds, algo.population.points,
    algo.population.scaled_points, algo.population.raw_objectives,
    algo.population.penalized_objectives, algo.population.fitnesses,
    algo.population.optima_points, algo.population.optima_scaled_points,
):
    assert arr.dtype == npfloat, f"Expected {{npfloat}}, got {{arr.dtype}}"
"""
    env = os.environ.copy()
    env["MGA_USE_32BIT"] = use_32bit
    env["MGA_JIT_ENABLED"] = "0"
    result = subprocess.run(
        [sys.executable, "-B", "-c", code],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"Subprocess failed:\n{result.stderr}"


def test_jit_enabled_end_to_end():
    """Verifies MGA_JIT_ENABLED=1 compiles and runs jitted parallel evaluation cleanly."""
    code = """
import numpy as np
from mga.commons.constants import JIT_ENABLED
from mga.commons.numba_overload import njit
from mga.problem_definition import OptimizationProblem
from mga.mhmga import MGAProblem

assert JIT_ENABLED is True

@njit
def obj(x):
    out = np.empty(x.shape[0], dtype=np.float64)
    for i in range(x.shape[0]):
        out[i] = x[i, 0] ** 2 + x[i, 1] ** 2
    return out

prob = OptimizationProblem(obj, (np.zeros(2), np.ones(2)), maximize=False, vectorized=True)
algo = MGAProblem(prob, random_seed=5)
algo.configure(parallelize=True)
algo.add_niches(extrema_dims="all-min", diversity=1)
algo.update_hyperparameters(max_iter=3, pop_size=10, noptimal_rel=0.1)
algo.step()
res = algo.get_results()
assert res["optima"].shape == (4, 2)
"""
    env = os.environ.copy()
    env["MGA_JIT_ENABLED"] = "1"
    env["MGA_USE_32BIT"] = "0"
    env["NUMBA_THREADING_LAYER"] = "workqueue"
    result = subprocess.run(
        [sys.executable, "-B", "-c", code],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"Subprocess failed:\n{result.stderr}"
