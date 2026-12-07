# `src/mga/operators/` — Layer 1: Evolutionary Operators

## Summary
The `mga.operators` subpackage provides `@njit`-compiled selection, crossover, and mutation kernels called by `Population` during each generation.

---

## Module Breakdown

### 1. [`selection.py`](../../src/mga/operators/selection.py)
Implements parent selection for the three niche types, filling `out_indices` with three contiguous segments: `champ_count` clones of the best individual, `elite_count` top-ranked individuals, and `tourn_count` local tournament winners (each drawn from `tourn_size` random candidates). All public functions dynamically support `maximize=True/False` (and `maximize_secondary=True/False` for extrema):
- **`select_optimal`**: Selection for Niche 0 — global champion, top elites (deduplicated across all niches when `deduplicate=True`), and local tournament on `penalized_objectives`.
- **`select_extreme`**: Selection for Extrema niches (type `1`) — strict global extremum champion on `dim_vals` (tie-broken by objective), global deduplicated elites ranked by 2D Pareto non-dominated fronts in `(dim_vals, objectives)` ordered most-extreme-first within each front (with `_directional_fallback_scores` when n-optimal candidates are scarce), plus a local extreme-biased tournament.
- **`select_diverse`**: Local selection for Diversity niches (type `2`) — ranks n-optimal individuals by highest fitness strictly ahead of non-n-optimal individuals ranked by objective.
- **`is_duplicate_point`**: Fast early-exit floating-point near-clone check (`rtol=1e-5`, `atol=1e-6`) used to prevent elite collapse and duplicate diversity champions.
- **`_stabilize_sort`**: Deterministic tie-breaking helper activated when `random_seed` is set (`stable=True`).

### 2. [`crossover.py`](../../src/mga/operators/crossover.py)
- **`crossover_population`**: Shuffles each niche and pairs adjacent individuals for in-place recombination with probability `crossover_prob`.
- **`cx_one_point`** / **`cx_two_point`**: Single-point (for `ndim <= 2`) and two-point (for `ndim > 2`) segment-swapping operators.

### 3. [`mutation.py`](../../src/mga/operators/mutation.py)
Provides four `@njit(cache=True)` population mutation kernels covering the product of distribution (`gaussian` vs. `skew`) and variable type (`float` vs. `mixed`):
- **Continuous variables**: Gaussian perturbation or Azzalini skew-normal perturbation (controlled by `mutation_alpha`, allowing asymmetric step distributions).
- **Integer variables**: Perturbed and rounded to integer-valued floats.
- **Boolean variables**: Flipped with probability governed by `|N(0, sigma)| > U(0, 1)`.
