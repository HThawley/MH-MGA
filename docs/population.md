# `src/mga/population.py` — Population State & Evolutionary Mechanics

## Summary
`population.py` defines the `Population` container that holds all decision-space arrays, scaled-space projections, objective/constraint evaluations, parent buffers, optima/extrema history, and diversity statistics across all niches. It is implemented as a plain Python class using vectorized NumPy for array management and delegating computationally intensive nested loops to `@njit`-compiled kernels and module-level pseudo-methods.

---

## State Layout
Arrays are organized along two primary axes — `(num_niches, pop_size, ...)` for active individuals and `(num_niches, ...)` for niche-level summaries:
- **Decision & scaled space**: `points` `(N, P, D)`, `scaled_points` `(N, P, Ds)`, `parents` `(N, P_par, D)`, `scaled_centroids` `(N, Ds [+1])`.
- **Evaluation & feasibility**: `raw_objectives`, `violations`, `penalized_objectives`, `feasible_mask`, `noptimal_mask`, `fitnesses` (all `(N, P)`).
- **Niche metadata**: `niche_types` (`0` = optimum, `1` = extrema, `2` = diversity), `niche_target_dims`, `niche_is_min`.
- **Optima & extrema tracking**: `optima_points`, `optima_scaled_points`, `optima_raw_objectives`, `optima_violations`, `optima_penalized_objectives`, `optima_fitnesses`, `optima_noptimal_mask`, plus extrema ratchet arrays `extrema_true_points`, `extrema_true_vals`, `extrema_true_penalized_objectives`, and `extrema_true_valid`.

---

## Key Behaviours

### 1. Initialization & Dynamic Niche Growth
- `initialize_population(points)` supports empty (uniform random), 1D (single seed expanded via one recombination/mutation pass), 2D (broadcast across niches), and 3D (full population) inputs, followed by integrality rounding, bounds clipping, and space scaling.
- `add_diversity_niches` and `add_extrema_niches` extend niche metadata and declaratively grow all niche-indexed arrays (`_NICHE_ARRAYS`). If feasible n-optimal solutions already exist, `_populate_from_noptimal_pool` warm-starts new niches by seeding slot 0 with distinct existing champions and recombining/mutating pairs from the feasible n-optimal pool.
- `resize(num_niches, pop_size, parent_size)` dynamically adjusts array dimensions (shrinking `pop_size` via local selection to retain the best individuals).

### 2. Parent Selection & Offspring Generation
- `select_parents()` dispatches each niche to the appropriate `@njit` kernel in `mga.operators.selection`:
  - **Niche 0**: global cost champion + global deduplicated elites across all niches + local tournament.
  - **Extrema niches**: global lexicographic champion + global deduplicated elites on `dim_k` (with directional fallback) + local tournament.
  - **Diversity niches**: local fitness selection with objective fallback.
- `generate_offspring()` clones parents to `pop_size`, applies crossover (`mga.operators.crossover`) and Gaussian/skew-normal mutation (`mga.operators.mutation`), preserves elites (`_preserve_elites`: slot 0 holds the niche champion; slot 1 in extrema niches preserves `extrema_true_points[i]`), clips bounds, and updates `scaled_points`.

### 3. Optima, Extrema & Diversity Tracking (`track_optima`)
1. Updates `feasible_mask` (`violations == 0`), finds the global best feasible solution (`_track_global_optimum`), updates `noptimal_threshold` and `noptimal_mask`, and intersects `feasible_mask &= noptimal_mask`.
2. **Extrema niches (`_track_extrema_niches`)**: Tracks both the strict true extremum (`extrema_true_*`, guarded by `extrema_true_valid`) via `_find_true_extremum_njit` and the lowest-cost relaxed champion within `eff_epsilon` via `_find_relaxed_champion_njit`.
3. **Diversity niches (`_track_diversity_niches`)**: Uses `_find_best_diversity_in_niche_njit` to select the highest-fitness feasible n-optimal individual that is not a near-duplicate of Niche 0 or any preceding n-optimal niche champion.

### 4. `@njit` Pseudo-Methods
Only the three nested-loop scanning routines remain `@njit`-compiled at module scope:
- `_find_true_extremum_njit`
- `_find_relaxed_champion_njit`
- `_find_best_diversity_in_niche_njit`

`load_problem_to_population(population, problem)` binds bounds, integrality/booleanality masks, sense (`maximize`), and `scaled_ndim` from an `OptimizationProblem` onto a `Population` instance.
