# `src/mga/population.py` — Population State & Evolutionary Mechanics

## Summary
`population.py` defines the `Population` container that holds all decision-space arrays, scaled-space projections, objective/constraint evaluations, parent buffers, optima/extrema history, and diversity statistics across all niches. It is implemented as a plain Python class using vectorized NumPy for array management and delegating computationally intensive nested loops to `@njit`-compiled kernels and module-level pseudo-methods.

---

## State Layout
Arrays are organized along two primary axes — `(num_niches, pop_size, ...)` for active individuals and `(num_niches, ...)` for niche-level summaries:
- **Decision & scaled space**: `points` `(N, P, D)`, `scaled_points` `(N, P, Ds)`, `parents` `(N, P_par, D)`, `scaled_centroids` `(N, Ds [+1])`.
- **Evaluation & feasibility**: `raw_objectives`, `violations`, `penalized_objectives`, `feasible_mask`, `noptimal_mask`, `fitnesses` (all `(N, P)`).
- **Niche metadata**: `niche_types` (`0` = optimum, `1` = extrema, `2` = diversity) and `niche_directions` `(N, Ds)` storing unit direction vectors for extrema niches (zero-rows for optimum/diversity). `niche_target_dims` and `niche_is_min` remain available as backwards-compatible derived properties (`(-1, False)` for non-axis-aligned directions).
- **Optima tracking**: `optima_points`, `optima_scaled_points`, `optima_raw_objectives`, `optima_violations`, `optima_penalized_objectives`, `optima_fitnesses`, and `optima_noptimal_mask`.

---

## Key Behaviours

### 1. Initialization & Dynamic Niche Growth
- `initialize_population(points)` supports empty (uniform random), 1D (single seed expanded via one recombination/mutation pass), 2D (broadcast across niches), and 3D (full population) inputs, followed by integrality rounding, bounds clipping, and space scaling.
- `add_diversity_niches`, `add_extrema_directions`, and `add_extrema_niches` extend niche metadata and declaratively grow all niche-indexed arrays (`_NICHE_ARRAYS`, including `niche_directions`). If feasible n-optimal solutions already exist, `_populate_from_noptimal_pool` warm-starts new niches by seeding slot 0 with distinct existing champions and recombining/mutating pairs from the feasible n-optimal pool.
- `resize(num_niches, pop_size, parent_size)` dynamically adjusts array dimensions (shrinking `pop_size` via local selection to retain the best individuals).

### 2. Parent Selection & Offspring Generation
- `select_parents()` dispatches each niche to the appropriate `@njit` kernel in `mga.operators.selection`:
  - **Niche 0**: global cost champion + global deduplicated elites across all niches + local tournament.
  - **Extrema niches**: global lexicographic champion + global deduplicated elites on the directional projection `scaled_points @ niche_directions[i]` (with directional fallback) + local tournament.
  - **Diversity niches**: local fitness selection with objective fallback.
- `generate_offspring()` clones parents to `pop_size`, applies crossover (`mga.operators.crossover`) and Gaussian/skew-normal mutation (`mga.operators.mutation`), preserves elites (`_preserve_elites`: slot 0 holds each niche's champion), clips bounds, and updates `scaled_points`.

### 3. Optima, Extrema & Diversity Tracking (`track_optima`)
1. Updates `feasible_mask` (`violations == 0`), finds the global best feasible solution (`_track_global_optimum`), updates `noptimal_threshold` and `noptimal_mask`, and intersects `feasible_mask &= noptimal_mask`.
2. **Extrema niches (`_track_extrema_niches`)**: Tracks the strict feasible n-optimal extremum (tie-broken by best penalized objective) directly in `optima_*[i]` via `_find_true_extremum_njit`.
3. **Diversity niches (`_track_diversity_niches`)**: Uses `_find_best_diversity_in_niche_njit` to select the highest-fitness feasible n-optimal individual that is not a near-duplicate of Niche 0 or any preceding n-optimal niche champion.

### 4. `@njit` Pseudo-Methods
Only the three nested-loop scanning routines remain `@njit`-compiled at module scope:
- `_dot_njit`: inline `@njit` dot product used by directional extrema kernels.
- `_find_true_extremum_njit`: scans all feasible n-optimal points for the strict directional extremum maximizing $\mathbf{d}_i \cdot \mathbf{s}$ (tie-broken by penalized objective), stored in `extrema_*`.
- `_find_pareto_knee_njit`: scans all feasible n-optimal points for the Pareto knee minimizing normalized L1 distance (`x_norm + c_norm`, projection normalized by $\mathbf{d}_i \cdot (\mathbf{s}_{\text{ext}} - \mathbf{s}_{\text{opt}})$ and cost normalized by the MGA slack) to the utopia point, stored in `optima_*` (falling back to the strict extremum on 2-point, flat, or concave fronts).
- `_find_best_diversity_in_niche_njit`

`load_problem_to_population(population, problem)` binds bounds, integrality/booleanality masks, sense (`maximize`), and `scaled_ndim` from an `OptimizationProblem` onto a `Population` instance.
