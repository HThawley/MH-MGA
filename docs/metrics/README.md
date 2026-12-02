# `src/mga/metrics/` — Layer 1: Distances, Fitness & Diversity Metrics

## Summary
The `mga.metrics` subpackage implements `@njit`-compiled geometric distance functions, niche-repulsion fitness evaluation, and population-level diversity metrics used for both evolutionary pressure and run diagnostics.

---

## Module Breakdown

### 1. [`distances.py`](../../src/mga/metrics/distances.py)
Inlined `@njit(fastmath=True)` vector distance primitives:
- **`_minkowski_distance`**: L1 (`power=1`) and L2 (`power=2`) spatial distance between two vectors.
- **`_angular_separation`** / **`_angular_separation_ext`**: Computes `1 - cos(theta)` in `[0, 2]` between `(p - anchor)` and `(c - anchor)`, optionally appending a scaled objective coordinate (`_ext`).

### 2. [`fitness.py`](../../src/mga/metrics/fitness.py)
Computes the diversity fitness of every individual as its minimum separation to the centroid of any *other* niche (encouraging niches to repel one another across the near-optimal region):
- **`evaluate_fitness_distance`**: Minimum L1 or L2 distance to another niche's centroid, optionally including `raw_objectives * objective_scaler` as an extra dimension.
- **`evaluate_fitness_angular`**: Minimum angular separation from other non-zero niche centroids, anchored at Niche 0's optimum (`centroids[0]`).

### 3. [`diversity.py`](../../src/mga/metrics/diversity.py)
Population-level diversity and spread metrics evaluated on near-optimal solutions:
- **`volume_estimation_by_shadow_addition` (VESA)**: Sums the 2D convex hull areas (via Andrew's Monotone Chain + Shoelace formula) across all pairwise coordinate projections.
- **`mean_of_shannon_of_projections`** / **`min_of_shannon_of_projections`**: Normalized Shannon entropy (with Miller-Madow bias correction) of 1D histograms projected along each scaled dimension.
- **`sum_of_fitness`**, **`mean_of_fitness`**, **`std`**, **`var`**: Per-niche fitness summaries restricted to `noptimal_mask`.
