# `src/mga/utils/` — Layer 2: Logging, Termination, Validation & Plotting

## Summary
The `mga.utils` subpackage provides supporting infrastructure for running, monitoring, terminating, and visualising MGA experiments.

---

## Module Breakdown

### 1. [`logger.py`](../../src/mga/utils/logger.py)
- **`FilePrinter`**: Buffered CSV writer that periodically flushes rows to disk using a temporary-file copy/replace pattern to reduce corruption risk on interruption.
- **`Logger`**: Manages six CSV outputs per run prefix:
  - `*-niche_metrics.csv`: Per-iteration objective, penalty, n-optimality, and fitness for every niche champion.
  - `*-diversity.csv`: Per-iteration VESA, Shannon index, and fitness spread statistics.
  - `*-extrema_tracking.csv`: Per-iteration `extremum`, `knee`, `optimum_ref`, `extremum_obj`, `knee_obj`, and `optimal_obj` for all extrema niches.
  - `*-evolution.csv`: Detailed per-iteration coordinates of all niche champions (when `detailed=True`).
  - `*-noptima.csv`: Final summary table of all niche n-optima written on `finalize()`.
  - `*-extrema.csv`: Final summary table of identified extrema (strict extremum tie-broken by objective) for all extrema niches written on `finalize()`.

### 2. [`termination.py`](../../src/mga/utils/termination.py)
Composable stopping criteria inheriting from `Convergence` (callable with the `MGAProblem` instance, returning `True` when satisfied):
- **`Maxiter`**: Stops after a fixed number of iterations.
- **`Timeout`**: Stops after an elapsed wall-clock or `perf_counter` duration.
- **`FixedValue`**: Stops once a monitored attribute crosses a target threshold.
- **`ArithmeticStagnation`**: Stops after `niter` consecutive iterations with per-step improvement below a threshold.
- **`GradientStagnation`**: Stops once the rolling average improvement over a `window` falls below a threshold.
- **`MultiConvergence`**: Combines multiple criteria with `"or"` or `"and"` logic.

### 3. [`typing.py`](../../src/mga/utils/typing.py)
Runtime input validation and formatting helpers used by `OptimizationProblem` and `MGAProblem` (`sanitize_type`, `sanitize_array_type`, `sanitize_range`, `format_and_sanitize_ditherer`, and numeric/array-like predicates).

### 4. [`plotting.py`](../../src/mga/utils/plotting.py)
Matplotlib/Seaborn helpers for inspecting logged runs and 2D test landscapes (`plot_opt_path_2d`, `plot_noptima`, `plot_vesa`, `plot_shannon`, `plot_stat_evolution`, `plot_landscape`).

### 5. [`profiling.py`](../../src/mga/utils/profiling.py) *(Legacy)*
Standalone `@keeptime` / `Timekeeper` Numba timing utility; not used by the core `mga` runtime.
