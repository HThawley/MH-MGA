# `src/mga/evaluator.py` — Objective Evaluation Factory

## Summary
`evaluator.py` constructs specialized evaluation functions matching the exact signature and return structure of an `OptimizationProblem`. By resolving flags (`numba`, `vectorized`, `constraints`, `return_scaled`, `parallelize`) once at configuration time, it avoids per-point branching during optimisation.

---

## Entry Point: `construct(...)`
Dispatches to either:
1. **`construct_njit_eval_func(vectorized, constraints, return_scaled, parallelize)`**: Used when the objective is a Numba `CPUDispatcher` and `fkwargs` is empty. Compiles a specialized `@njit(parallel=parallelize)` kernel using `prange` over all `N = num_niches * pop_size` individuals, wrapped in a thin Python adapter that unpacks the contiguous NumPy arrays from `Population` (`points`, `raw_objectives`, `violations`, `penalized_objectives`, `scaled_points`, `violation_factor`).
2. **`construct_python_eval_func(vectorized, constraints, return_scaled)`**: Fallback for standard Python objectives or objectives requiring `fkwargs`. Calls `objective_func(..., *fargs, **fkwargs)` either in a single flattened `(N, ndim)` batch (`vectorized=True`) or point-by-point (`vectorized=False`).

---

## Return Conventions & Penalty Calculation
Depending on `(constraints, return_scaled)`, the objective function is expected to return:
- `(False, False)` → `raw_obj`
- `(True, False)` → `(raw_obj, violations)`
- `(False, True)` → `(raw_obj, scaled_points)`
- `(True, True)` → `(raw_obj, violations, scaled_points)`

In all cases, `penalized_objectives` is updated in-place as `raw_objectives + violations * violation_factor` (or copied directly from `raw_objectives` when `constraints=False`).
