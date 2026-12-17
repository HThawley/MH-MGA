# `src/mga/mhmga.py` — Top-Level MGA Orchestrator

## Summary
`mhmga.py` defines `MGAProblem`, the primary user-facing entry point for configuring and running the Modelling to Generate Alternatives (MGA) algorithm. It validates user inputs, manages the niche recipe, coordinates the `Population` container and `evaluator`, and drives the evolutionary loop until termination criteria are met.

---

## Core Concepts & Responsibilities

### 1. Three-Tier Configuration Interface
`MGAProblem` separates runtime plumbing, structural algorithm settings, and tunable evolutionary hyperparameters into three distinct methods (each with a matching `reset_*()` method):

- **`configure(...)`**: Runtime and execution options — `log_dir`, `log_freq`, `random_seed` (which also enables deterministic `stable_sort` when set), `parallelize` (controls Numba `prange` in the evaluator), per-iteration `callback`, `disp_rate`, and `verbose`.
- **`update_settings(...)`**: Structural fitness and space settings — `include_obj_in_fitness`, `fitness_method` (`"angular"`, `"l1"`, or `"l2"`), `space_scaler` (`None`, `"bounds"`, 1D scaling vector, or 2D projection matrix), and `objective_scaler`. Guards against changing `scaled_ndim` after niches have already been allocated.
- **`update_hyperparameters(...)`**: Evolutionary controls — `max_iter`, `pop_size`, selection counts (`champ_count`, `elite_count`, `tourn_count` with `-1` auto-fill and fractional-of-`pop_size` support), `tourn_size`, ditherable rates (`mutation_prob`, `mutation_sigma`, `crossover_prob`), `mutation_alpha` (skew-normal asymmetry), `violation_factor`, near-optimal slack (`noptimal_rel`, `noptimal_abs`), `niche_elitism`, and `mutation_scaler`.

### 2. Niche Allocation (`add_niches`, `add_extrema_directions`, `add_extrema_niches`, `add_diversity_niches`)
Every `MGAProblem` starts with Niche 0 (the global cost/objective optimum). Additional niches can be appended before or between calls to `step()`:
- **Extrema niches (type `1`)**: Dedicated directional niches maximizing $\mathbf{d}_i \cdot \mathbf{s}$ along arbitrary unit direction vectors in scaled space.
  - `add_extrema_directions(directions, ...)` and `add_niches(extrema_directions=...)` accept an explicit `(K, scaled_ndim)` array, any registered preset string (e.g. `"all"`, `"all-min"`, `"all-max"`, `"simplex"`, `"diagonals:16"`, `"sobol-sphere:12"`, `"all+simplex"`), a custom generator callable, or a sequence mixing any of these, with automatic cosine-similarity deduplication against existing extrema niches.
  - Backwards-compatible `add_extrema_niches(target_dims, is_min)` and `add_niches(extrema_dims=..., extrema_is_min=...)` remain fully supported (with `niche_target_dims` and `niche_is_min` exposed as derived properties).
- **Diversity niches (type `2`)**: Standard centroid-repulsion niches that spread across the near-optimal region.

### 3. Main Optimisation Loop (`step`)
On the first call to `step(convergence_criteria=None, evaluate_initial=None)`, `MGAProblem` instantiates `Population`, loads the `OptimizationProblem`, seeds initial points (`x0` / `starting_points` or uniform random), and evaluates initial objectives (or loads pre-evaluated `starting_objectives` / `starting_constraints`). Subsequent `step()` calls synchronize updated settings/hyperparameters and resume evolution.

Each iteration executes `_run_iteration()`:
1. Dither mutation and crossover parameters (`dither_probabilities`).
2. Select parent pools (`select_parents`).
3. Generate offspring via cloning, crossover, mutation, elitism, bounds clipping, and space scaling (`generate_offspring`).
4. Evaluate objectives, constraint violations, and optional objective-computed scaled coordinates (`_evaluate_points`).
5. Compute niche-repulsion fitness (`evaluate_fitness`).
6. Update global optimum, extrema ratchets, and diversity niche champions (`track_optima`).
7. Update population diversity metrics (`evaluate_diversity`).

Graceful `KeyboardInterrupt` handling allows long runs to terminate cleanly and still return results via `get_results()`.

### 4. Recombination Inspection (`inspect_recombination`)
Executes a single isolated round of selection, crossover, and mutation on a supplied single-niche population and returns both parent and offspring arrays for hyperparameter diagnostics.
