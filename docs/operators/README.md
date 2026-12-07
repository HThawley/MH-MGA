# `src/mga/operators/` — Layer 1: Evolutionary Operators

## Summary
The `mga.operators` subpackage provides `@njit`-compiled selection, crossover, and mutation kernels called by `Population` during each generation.

---

## Module Breakdown

### 1. [`selection.py`](../../src/mga/operators/selection.py)
Implements both local (within-niche) and global (cross-niche) parent selection, filling `out_indices` with three contiguous segments: `champ_count` clones of the best individual, `elite_count` top-ranked individuals, and `tourn_count` tournament winners (each drawn from `tourn_size` random local candidates).
- **`selection`**: Standard single-criterion selection (used for local objective selection).
- **`selection_with_fallback`**: Local selection prioritizing a secondary criterion (`fitness` or `dim_k`) among near-optimal individuals, falling back to `penalized_objectives` when too few near-optimal points exist.
- **`selection_global_cost`**: Parent selection for Niche 0 — global champion and global deduplicated elites across all niches, combined with a local tournament within Niche 0.
- **`selection_global_extrema`**: Parent selection for Extrema niches (type `1`) — strict global extremum champion on `dim_k` (tie-broken by objective), global deduplicated elites ranked by 2D Pareto non-dominated fronts in `(dim_k, objective)` ordered most-extreme-first within each front (using `_calculate_directional_fallback_scores` when n-optimal candidates are scarce), plus a local tournament favouring Pareto-dominating then more extreme candidates.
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
