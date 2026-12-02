# `src/mga/problem_definition.py` — Problem Definition

## Summary
`problem_definition.py` defines `OptimizationProblem`, the immutable-style specification of a black-box optimisation task passed into `MGAProblem`. It validates the objective callable, variable bounds, integrality flags, and evaluation conventions.

---

## `OptimizationProblem`
Encapsulates everything needed to evaluate candidate solutions:
- **`objective`**: Callable evaluating either a single 1D point (`vectorized=False`) or a 2D batch of shape `(N, ndim)` (`vectorized=True`). Automatically detects whether `objective` is a Numba `CPUDispatcher` (`objective_jitted`) to enable the parallel `@njit` evaluation path.
- **`bounds`**: Tuple `(lower_bounds, upper_bounds)` of finite, equal-length numeric arrays cast to `npfloat`, defining `ndim`.
- **`maximize`**: Boolean optimisation sense (`False` for minimisation, `True` for maximisation).
- **`constraints`**: If `True`, `objective` returns `(raw_obj, violation)` where `violation == 0` indicates feasibility.
- **`return_scaled` & `scaled_ndim`**: If `True`, `objective` also returns pre-projected coordinates in the evaluation space (e.g., aggregated technology capacities), bypassing `Population._scale_points()`.
- **`integrality` & `booleanality`**: Per-dimension boolean mask for integer variables; `booleanality` is automatically inferred for integer variables with `upper - lower == 1`.
- **`fargs` & `fkwargs`**: Extra positional and keyword arguments forwarded to `objective`. *(Note: supplying non-empty `fkwargs` disables the `@njit` evaluation fast path because Numba does not support arbitrary `**kwargs` forwarding.)*
