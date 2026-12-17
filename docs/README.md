# `mga` Codebase Architecture & Module Documentation

## Overview
**MH-MGA** (Meta-Heuristic Modelling to Generate Alternatives) is a Numba-accelerated evolutionary optimisation library for black-box functions. Given an objective function, variable bounds, optional constraints, and an optional projection into an evaluation/decision space, it simultaneously searches for:

1. **Global optimum** (Niche 0),
2. **Directional extrema** along arbitrary unit directions (or coordinate axes) in scaled space (Extrema niches, type `1`), and
3. **Topologically diverse near-optimal alternatives** via centroid repulsion (Diversity niches, type `2`).

All near-optimal search operates within a configurable cost/objective slack (`noptimal_rel`, `noptimal_abs`) relative to the best feasible solution found so far.

---

## High-Level Architecture & Dependency Layers

```mermaid
flowchart TD
    User["User Scripts (e.g. run.py)"] --> MGA["mhmga.py (MGAProblem)"]
    MGA --> Prob["problem_definition.py (OptimizationProblem)"]
    MGA --> Eval["evaluator.py (Python & Parallel @njit Evaluators)"]
    MGA --> Pop["population.py (Population)"]
    MGA --> Dir["directions.py (Direction Generators & Registry)"]
    MGA --> Utils["utils/ (Logger, Termination, Typing, Plotting)"]
    Pop --> Dir
    Pop --> Ops["operators/ (Selection, Crossover, Mutation)"]
    Pop --> Metrics["metrics/ (Distances, Fitness, Diversity)"]
    Pop --> Commons["commons/ (Constants, Types, Numba Overload, Utils)"]
    Ops --> Commons
    Metrics --> Commons
    Post["postprocessing/ (Space Projection & Subset Selection)"] --> Metrics
```

---

## Module & Subpackage Directory Index

| Layer | Module / Subpackage | Documentation | Intended Functionality |
| :--- | :--- | :--- | :--- |
| **Top** | `src/mga/mhmga.py` | [`mhmga.md`](./mhmga.md) | Top-level `MGAProblem` orchestrator: configuration, settings, hyperparameters, niche allocation, and the main evolutionary loop. |
| **Core** | `src/mga/problem_definition.py` | [`problem_definition.md`](./problem_definition.md) | `OptimizationProblem` container encapsulating the black-box objective, bounds, integrality/booleanality, and evaluation flags. |
| **Core** | `src/mga/population.py` | [`population.md`](./population.md) | `Population` state container managing all niche arrays, scaling, resizing, optima/extrema tracking, and calls to `@njit` kernels. |
| **Core** | `src/mga/directions.py` | [`directions.md`](./directions.md) | Unit direction vector normalization, cosine-similarity deduplication, pluggable direction generator registry, and composable preset resolver. |
| **Core** | `src/mga/evaluator.py` | [`evaluator.md`](./evaluator.md) | Factory constructing Python or Numba-parallel (`prange`) evaluators tailored to vectorized/scalar, constrained, and scaled objectives. |
| **Layer 0** | `src/mga/commons/` | [`commons/README.md`](./commons/README.md) | Environment-driven runtime flags (`MGA_JIT_ENABLED`, `MGA_USE_32BIT`), precision types, `@njit` fallbacks, and low-level `argm` helpers. |
| **Layer 1** | `src/mga/operators/` | [`operators/README.md`](./operators/README.md) | `@njit` evolutionary operators: local & global parent selection, one/two-point crossover, and Gaussian/skew-normal mixed-type mutation. |
| **Layer 1** | `src/mga/metrics/` | [`metrics/README.md`](./metrics/README.md) | `@njit` distance metrics (Minkowski L1/L2, angular separation), niche-repulsion fitness, and population diversity metrics (VESA, Shannon). |
| **Layer 2** | `src/mga/postprocessing/` | [`postprocessing/README.md`](./postprocessing/README.md) | Post-hoc space projection and greedy subset selection (`max-min` distance/angular and `vesa` dispersion) for distilling final alternatives. |
| **Layer 2** | `src/mga/utils/` | [`utils/README.md`](./utils/README.md) | Buffered CSV logging, composable termination criteria, input validation helpers, diagnostic plotting, and legacy profiling utilities. |
