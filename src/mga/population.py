import numpy as np

from mga.commons.numba_overload import njit
from mga.commons.types import npint, npintp, npfloat
import mga.commons.utils as utils
from mga.problem_definition import OptimizationProblem
from mga.operators import selection, crossover, mutation
from mga.metrics import fitness, diversity
from mga.directions import axes_to_directions, direction_to_axis, normalize_directions


class Population:
    """
    Manages the state and evolution of the entire population across all niches.
    """

    _NICHE_ARRAYS = (
        "points",
        "scaled_points",
        "raw_objectives",
        "violations",
        "penalized_objectives",
        "feasible_mask",
        "fitnesses",
        "noptimal_mask",
        "scaled_centroids",
        "niche_directions",
        "parents",
        "optima_points",
        "optima_scaled_points",
        "optima_raw_objectives",
        "optima_violations",
        "optima_penalized_objectives",
        "optima_fitnesses",
        "optima_noptimal_mask",
        "extrema_points",
        "extrema_scaled_points",
        "extrema_raw_objectives",
        "extrema_violations",
        "extrema_penalized_objectives",
        "extrema_noptimal_mask",
    )

    _POP_ARRAYS = (
        "points",
        "scaled_points",
        "raw_objectives",
        "violations",
        "penalized_objectives",
        "feasible_mask",
        "fitnesses",
        "noptimal_mask",
    )

    def __init__(
        self,
        num_niches: int,
        pop_size: int,
        ndim: int,
        stable_sort: bool,
        rng: np.random.Generator,
        include_obj_in_fitness: bool,
        niche_types: np.ndarray,
        niche_target_dims: np.ndarray | None = None,
        niche_is_min: np.ndarray | None = None,
        niche_directions: np.ndarray | None = None,
        scaled_ndim: int | None = None,
    ):
        self.num_niches = int(num_niches)
        self.pop_size = int(pop_size)
        self.ndim = int(ndim)
        if niche_directions is not None:
            dirs = np.ascontiguousarray(niche_directions, dtype=npfloat)
            if dirs.ndim != 2 or dirs.shape[0] != self.num_niches:
                raise ValueError(
                    f"'niche_directions' must have shape (num_niches={self.num_niches}, scaled_ndim). Got {dirs.shape}."
                )
            self.scaled_ndim = int(dirs.shape[1])
            self.niche_directions = dirs
        else:
            self.scaled_ndim = int(scaled_ndim) if scaled_ndim is not None else int(ndim)
            self.niche_directions = np.zeros((self.num_niches, self.scaled_ndim), dtype=npfloat)
            if niche_target_dims is not None and niche_is_min is not None:
                for i in range(self.num_niches):
                    if niche_types[i] == 1:
                        dim_k = int(niche_target_dims[i])
                        if 0 <= dim_k < self.scaled_ndim:
                            self.niche_directions[i, dim_k] = npfloat(-1.0 if niche_is_min[i] else 1.0)

        self.parent_size = 0
        self.stable_sort = bool(stable_sort)
        self.rng = rng
        self.include_obj_in_fitness = bool(include_obj_in_fitness)

        self.niche_types = np.asarray(niche_types, dtype=npint)
        self.integrality = np.zeros(ndim, dtype=np.bool_)
        self.booleanality = np.zeros(ndim, dtype=np.bool_)
        self.maximize = False
        self.scaling_in_obj_func = False
        self.is_continuous_space = True
        self.lower_bounds = np.empty(ndim, dtype=npfloat)
        self.upper_bounds = np.empty(ndim, dtype=npfloat)
        self.problem_loaded = False
        self.hyperparameters_set = False
        self.optimum_given = False

        # Hyperparameters
        self.champ_count = 0
        self.elite_count = 0
        self.tourn_count = 0
        self.tourn_size = 0
        self.mutation_prob = np.empty(2, dtype=npfloat)
        self.mutation_sigma = np.empty(2, dtype=npfloat)
        self.log_mutation_sigma = np.empty(2, dtype=npfloat)
        self.mutation_alpha = npfloat(0.0)
        self.crossover_prob = np.empty(2, dtype=npfloat)
        self.current_mutation_prob = npfloat(0.0)
        self.current_mutation_sigma = npfloat(0.0)
        self.current_crossover_prob = npfloat(0.0)
        self.niche_elitism = False
        self.noptimal_rel = npfloat(0.0)
        self.noptimal_abs = npfloat(0.0)
        self.violation_factor = npfloat(0.0)
        self.mutation_scaler = np.empty(ndim, dtype=npfloat)
        self.space_scaler = np.ones((1, ndim), dtype=npfloat)
        self.objective_scaler = npfloat(1.0)
        self.fitness_method = 2
        self.do_skew_mutation = False
        self.use_cx_two_point = self.ndim > 2

        # Diversity metrics
        self.vesa = npfloat(0.0)
        self.shannon = npfloat(0.0)
        self.mean_fitness = npfloat(0.0)
        self.stds = np.empty(0, dtype=npfloat)
        self.variances = np.empty(0, dtype=npfloat)

        # Population arrays
        self.points = np.zeros((self.num_niches, self.pop_size, self.ndim), dtype=npfloat)
        self.raw_objectives = np.zeros((self.num_niches, self.pop_size), dtype=npfloat)
        self.violations = np.zeros((self.num_niches, self.pop_size), dtype=npfloat)
        self.penalized_objectives = np.zeros((self.num_niches, self.pop_size), dtype=npfloat)
        self.feasible_mask = np.zeros((self.num_niches, self.pop_size), dtype=np.bool_)
        self.fitnesses = np.zeros((self.num_niches, self.pop_size), dtype=npfloat)
        self.noptimal_mask = np.zeros((self.num_niches, self.pop_size), dtype=np.bool_)
        self.parents = np.zeros((self.num_niches, 0, self.ndim), dtype=npfloat)
        self.parent_indices = np.zeros((0,), dtype=npintp)

        # Optima & extrema tracking
        self.optima_points = np.zeros((self.num_niches, self.ndim), dtype=npfloat)
        self.optima_raw_objectives = np.zeros(self.num_niches, dtype=npfloat)
        self.optima_violations = np.zeros(self.num_niches, dtype=npfloat)
        self.optima_penalized_objectives = np.zeros(self.num_niches, dtype=npfloat)
        self.optima_fitnesses = np.zeros(self.num_niches, dtype=npfloat)
        self.optima_noptimal_mask = np.zeros(self.num_niches, dtype=np.bool_)
        self.extrema_points = np.zeros((self.num_niches, self.ndim), dtype=npfloat)
        self.extrema_raw_objectives = np.zeros(self.num_niches, dtype=npfloat)
        self.extrema_violations = np.zeros(self.num_niches, dtype=npfloat)
        self.extrema_penalized_objectives = np.zeros(self.num_niches, dtype=npfloat)
        self.extrema_noptimal_mask = np.zeros(self.num_niches, dtype=np.bool_)
        self.noptimal_threshold = npfloat(0.0)
        self.current_optimum = npfloat(0.0)
        self._allocate_scaled_arrays()

    # =====================================================================
    # Initialization & Niche Allocation
    # =====================================================================

    def _load_optimum(
        self,
        point: np.ndarray,
        objective: float,
        violation: float,
        violation_factor: float,
    ):
        if point.ndim > 0 and point.size > 0:
            if point.ndim != 1:
                raise ValueError("optimum point should be 1D")
            if point.shape[0] != self.ndim:
                raise ValueError(f"optimum point should have length {self.ndim}. Got: {point.shape[0]}")

            self.optimum_given = True
            self.optima_points[0, :] = point

        self.optima_raw_objectives[0] = objective
        self.optima_violations[0] = violation
        self.optima_penalized_objectives[0] = objective + violation_factor * violation
        self.optima_noptimal_mask[0] = False

    def initialize_population(self, points: np.ndarray):
        """
        Populates the population points uniformly or from seed point(s).
        """
        if not self.problem_loaded:
            raise RuntimeError("Problem not loaded. Load problem before populating.")
        if not self.hyperparameters_set:
            raise RuntimeError("Please set hyperparameters before populating")

        if points.ndim == 0 or points.size == 0:
            self._populate_randomly(0, self.num_niches)
        elif points.ndim == 1:
            if points.shape[0] != self.ndim:
                raise ValueError(f"1D 'points' should have shape ({self.ndim},). Got {points.shape}.")
            prev_parent_size = self.parent_size
            self._resize_parent_size(1)
            self.parents[:, 0, :] = points
            self.generate_offspring()
            self._resize_parent_size(prev_parent_size)
        elif points.ndim == 2:
            if points.shape != (self.pop_size, self.ndim):
                raise ValueError(
                    f"2D 'points' should have shape (pop_size={self.pop_size}, ndim={self.ndim}). Got {points.shape}."
                    " If you are supplying (num_niches, ndim), try reshaping to (num_niches, 1, ndim)"
                )
            self.points[:] = points
        elif points.ndim == 3:
            if points.shape != (self.num_niches, self.pop_size, self.ndim):
                raise ValueError(
                    f"3D 'points' should have shape (num_niches={self.num_niches}, pop_size={self.pop_size}, "
                    f"ndim={self.ndim}). Got {points.shape}"
                )
            self.points[:] = points
        else:
            raise ValueError(f"'points' should be 1D, 2D, or 3D array. Got {points.ndim}D array.")

        if self.optimum_given:
            self.points[0, 0, :] = self.optima_points[0]

        self._apply_integrality()
        self._apply_bounds()
        self._scale_points()

    def _populate_randomly(self, start_idx: int, end_idx: int):
        """Populates a slice of niches with uniform random points within bounds."""
        shape = (end_idx - start_idx, self.pop_size, self.ndim)
        self.points[start_idx:end_idx] = self.rng.uniform(
            self.lower_bounds, self.upper_bounds, size=shape
        ).astype(npfloat, copy=False)

    def _populate_from_noptimal_pool(self, start_idx: int, end_idx: int):
        """
        Seeds newly added niches (`start_idx` to `end_idx`) from existing distinct
        n-optimal champions and feasible n-optimal population points via uniform
        crossover and Gaussian mutation.
        """
        # 1. Gather distinct n-optimal champions from existing niches [0, start_idx)
        champ_indices = []
        for c in range(start_idx):
            if self.optima_noptimal_mask[c] and not any(
                selection.is_duplicate_point(self.optima_scaled_points[c], self.optima_scaled_points[prev])
                for prev in champ_indices
            ):
                champ_indices.append(c)

        # 2. Gather coordinates of all feasible & n-optimal individuals in [0, start_idx)
        pool_coords = np.argwhere(self.feasible_mask[:start_idx])
        n_champs = len(champ_indices)
        n_pool = len(pool_coords)

        if n_champs == 0 and n_pool == 0:
            self._populate_randomly(start_idx, end_idx)
            return

        sigma_vals = self.current_mutation_sigma * self.mutation_scaler
        mut_prob = self.current_mutation_prob
        pool_points = (
            self.points[pool_coords[:, 0], pool_coords[:, 1]] if n_pool >= 2
            else (self.optima_points[champ_indices] if n_champs >= 2 else None)
        )

        for i in range(start_idx, end_idx):
            # Seed slot 0 with a distinct n-optimal champion (offset by 1 to prefer non-zero niches first)
            if n_champs > 0:
                c_idx = champ_indices[(i - start_idx + (1 if n_champs > 1 else 0)) % n_champs]
                self.points[i, 0, :] = self.optima_points[c_idx]
                self.optima_points[i, :] = self.optima_points[c_idx]
                self.optima_scaled_points[i, :] = self.optima_scaled_points[c_idx]
                self.optima_raw_objectives[i] = self.optima_raw_objectives[c_idx]
                self.optima_violations[i] = self.optima_violations[c_idx]
                self.optima_penalized_objectives[i] = self.optima_penalized_objectives[c_idx]
                self.optima_noptimal_mask[i] = True
            else:
                gi, gj = pool_coords[(i - start_idx) % n_pool]
                self.points[i, 0, :] = self.points[gi, gj]
                self._set_optimum(i, gi, gj)

            # Seed slots 1..pop_size-1 by recombining and mutating pairs from the pool
            n_children = self.pop_size - 1
            if n_children <= 0:
                continue

            if pool_points is not None:
                n_src = len(pool_points)
                p1 = pool_points[self.rng.integers(0, n_src, size=n_children)]
                p2 = pool_points[self.rng.integers(0, n_src, size=n_children)]
                cx_mask = self.rng.random((n_children, self.ndim)) < 0.5
                children = np.where(cx_mask, p1, p2)
            else:
                children = np.broadcast_to(self.points[i, 0], (n_children, self.ndim)).copy()

            mut_mask = self.rng.random((n_children, self.ndim)) < mut_prob
            noise = self.rng.normal(0.0, 1.0, size=(n_children, self.ndim)) * sigma_vals
            self.points[i, 1:, :] = (children + np.where(mut_mask, noise, 0.0)).astype(npfloat, copy=False)

    @property
    def niche_target_dims(self) -> np.ndarray:
        """Backwards-compatible view returning axis index for axis-aligned extrema niches, else -1."""
        dims = np.full(self.num_niches, -1, dtype=npint)
        for i in range(self.num_niches):
            if self.niche_types[i] == 1:
                dim_k, _ = direction_to_axis(self.niche_directions[i])
                dims[i] = dim_k
        return dims

    @property
    def niche_is_min(self) -> np.ndarray:
        """Backwards-compatible view returning True for negative axis-aligned extrema niches, else False."""
        mins = np.zeros(self.num_niches, dtype=np.bool_)
        for i in range(self.num_niches):
            if self.niche_types[i] == 1:
                _, is_min = direction_to_axis(self.niche_directions[i])
                mins[i] = is_min
        return mins

    def add_diversity_niches(self, num_new_niches: int):
        if num_new_niches <= 0:
            return
        num_old = self.num_niches
        num_total = num_old + num_new_niches

        self.niche_types = np.concatenate((self.niche_types, np.full(num_new_niches, 2, dtype=npint)))

        self.resize(num_niches=num_total)
        self._add_niche_clean_up(num_old, num_total)

    def add_extrema_directions(self, directions: np.ndarray):
        """Adds dedicated directional extrema niches with unit direction vectors (K, scaled_ndim)."""
        dirs = normalize_directions(directions, self.scaled_ndim)
        num_new_niches = dirs.shape[0]
        if num_new_niches == 0:
            return

        num_old = self.num_niches
        num_total = num_old + num_new_niches

        self.niche_types = np.concatenate((self.niche_types, np.full(num_new_niches, 1, dtype=npint)))
        self.resize(num_niches=num_total)
        self.niche_directions[num_old:num_total] = dirs
        self._add_niche_clean_up(num_old, num_total)

    def add_extrema_niches(self, target_dims: np.ndarray, is_min: np.ndarray | None = None):
        """
        Adds extrema niches.
        - Legacy signature: `add_extrema_niches(target_dims, is_min)` for axis-aligned extrema.
        - Direction signature: `add_extrema_niches(directions)` when `is_min is None`.
        """
        if is_min is None:
            self.add_extrema_directions(target_dims)
            return
        dirs = axes_to_directions(target_dims, is_min, self.scaled_ndim)
        self.add_extrema_directions(dirs)

    def _add_niche_clean_up(self, num_old: int, num_total: int):
        if (
            self.problem_loaded
            and self.hyperparameters_set
            and num_old > 0
            and np.any(self.optima_noptimal_mask[:num_old])
        ):
            self._populate_from_noptimal_pool(num_old, num_total)
        else:
            self._populate_randomly(num_old, num_total)
        self._apply_integrality()
        self._apply_bounds()
        self._scale_points()

    # =====================================================================
    # Resizing & Configuration
    # =====================================================================

    def resize(
        self,
        num_niches: int = -1,
        pop_size: int = -1,
        parent_size: int = -1,
    ):
        """Resizes niche count, population size per niche, and/or parent pool size."""
        if num_niches != -1:
            self._resize_niche_size(num_niches)
        if pop_size != -1:
            self._resize_pop_size(pop_size)
        if parent_size != -1:
            self._resize_parent_size(parent_size)

    def update_hyperparameters(
        self,
        champ_count: int,
        elite_count: int,
        tourn_count: int,
        tourn_size: int,
        mutation_prob: np.ndarray,
        mutation_sigma: np.ndarray,
        mutation_alpha: float,
        crossover_prob: np.ndarray,
        niche_elitism: bool,
        noptimal_rel: float,
        noptimal_abs: float,
        violation_factor: float,
        mutation_scaler: np.ndarray,
    ):
        self.champ_count = int(champ_count)
        self.elite_count = int(elite_count)
        self.tourn_count = int(tourn_count)
        self.tourn_size = int(tourn_size)
        self.mutation_prob[:] = mutation_prob.astype(npfloat)
        self.mutation_sigma[:] = mutation_sigma.astype(npfloat)
        self.log_mutation_sigma[:] = np.log(mutation_sigma).astype(npfloat)
        self.mutation_alpha = npfloat(mutation_alpha)
        self.crossover_prob[:] = crossover_prob.astype(npfloat)
        self.niche_elitism = bool(niche_elitism)
        self.noptimal_rel = npfloat(noptimal_rel)
        self.noptimal_abs = npfloat(noptimal_abs)
        self.violation_factor = npfloat(violation_factor)
        self.mutation_scaler[:] = mutation_scaler.astype(npfloat)

        self.do_skew_mutation = abs(float(self.mutation_alpha)) > 1e-3
        self.dither_probabilities()
        self.hyperparameters_set = True

    def update_settings(
        self,
        include_obj_in_fitness: bool,
        fitness_method: int,
        space_scaler: np.ndarray,
        objective_scaler: float,
    ):
        new_inc_obj = bool(include_obj_in_fitness)
        realloc_centroids = new_inc_obj != self.include_obj_in_fitness
        self.include_obj_in_fitness = new_inc_obj
        self.fitness_method = int(fitness_method)
        self.objective_scaler = npfloat(objective_scaler)

        self.space_scaler = np.ascontiguousarray(space_scaler, dtype=npfloat)
        if not self.scaling_in_obj_func:
            new_scaled_ndim = self.space_scaler.shape[1]
            if new_scaled_ndim != self.scaled_ndim or realloc_centroids:
                self.scaled_ndim = int(new_scaled_ndim)
                self._allocate_scaled_arrays()
            self._rescale_bounds()
        elif realloc_centroids:
            self._allocate_scaled_arrays()

    # =====================================================================
    # Evolution Operators (Selection, Crossover, Mutation, Elitism)
    # =====================================================================

    def _generate_selection_indices(self, i: int, out_indices: np.ndarray):
        """Generates local selection indices for a single niche (used when shrinking pop_size)."""
        if i == 0:
            selection.select_optimal(
                out_indices,
                self.penalized_objectives[0],
                self.scaled_points[0],
                0,
                self.pop_size,
                self.maximize,
                self.champ_count,
                self.elite_count,
                self.tourn_count,
                self.tourn_size,
                self.rng,
                self.stable_sort,
                False,
            )
        elif self.niche_types[i] == 1:
            proj_vals = np.ascontiguousarray(self.scaled_points[i] @ self.niche_directions[i], dtype=npfloat)
            selection.select_extreme(
                out_indices,
                proj_vals,
                self.noptimal_mask[i],
                self.violations[i] == 0.0,
                self.penalized_objectives[i],
                self.scaled_points[i],
                self.noptimal_threshold,
                0,
                self.pop_size,
                self.maximize,
                True,
                self.champ_count,
                self.elite_count,
                self.tourn_count,
                self.tourn_size,
                self.rng,
                self.stable_sort,
            )
        else:
            selection.select_diverse(
                out_indices,
                self.fitnesses[i],
                self.noptimal_mask[i],
                self.penalized_objectives[i],
                self.maximize,
                self.champ_count,
                self.elite_count,
                self.tourn_count,
                self.tourn_size,
                self.rng,
                self.stable_sort,
            )

    def select_parents(self):
        """
        Selects parents for the next generation:
        - Niche 0 (cost optimum): global champ + global dedup'ed elites across all niches, local tournament.
        - Extrema niches (type 1): global Pareto-first extreme-ordered selection across all niches, local tournament.
        - Diversity niches (type 2): local niche selection.
        """
        total_pop = self.num_niches * self.pop_size
        flat_points = self.points.reshape((total_pop, self.ndim))
        flat_scaled_points = self.scaled_points.reshape((total_pop, self.scaled_ndim))
        flat_pen_obj = self.penalized_objectives.reshape(total_pop)
        flat_nopt_mask = self.noptimal_mask.reshape(total_pop)
        # Note: track_optima() masks feasible_mask with noptimal_mask; check violations == 0 for raw feasibility
        flat_feas_mask = (self.violations == 0.0).reshape(total_pop)

        for i in range(self.num_niches):
            local_offset = i * self.pop_size

            if i == 0:
                selection.select_optimal(
                    self.parent_indices,
                    flat_pen_obj,
                    flat_scaled_points,
                    local_offset,
                    self.pop_size,
                    self.maximize,
                    self.champ_count,
                    self.elite_count,
                    self.tourn_count,
                    self.tourn_size,
                    self.rng,
                    self.stable_sort,
                    True,
                )
                self.parents[0] = flat_points[self.parent_indices]
            elif self.niche_types[i] == 1:
                flat_proj_vals = np.ascontiguousarray(
                    flat_scaled_points @ self.niche_directions[i], dtype=npfloat
                )
                selection.select_extreme(
                    self.parent_indices,
                    flat_proj_vals,
                    flat_nopt_mask,
                    flat_feas_mask,
                    flat_pen_obj,
                    flat_scaled_points,
                    self.noptimal_threshold,
                    local_offset,
                    self.pop_size,
                    self.maximize,
                    True,
                    self.champ_count,
                    self.elite_count,
                    self.tourn_count,
                    self.tourn_size,
                    self.rng,
                    self.stable_sort,
                )
                self.parents[i] = flat_points[self.parent_indices]
            else:
                selection.select_diverse(
                    self.parent_indices,
                    self.fitnesses[i],
                    self.noptimal_mask[i],
                    self.penalized_objectives[i],
                    self.maximize,
                    self.champ_count,
                    self.elite_count,
                    self.tourn_count,
                    self.tourn_size,
                    self.rng,
                    self.stable_sort,
                )
                self.parents[i] = self.points[i, self.parent_indices]

    def generate_offspring(self):
        """Generates offspring from parents via cloning, crossover, mutation, and elitism."""
        if self.parent_size == self.pop_size:
            self.points[:] = self.parents
        else:
            idx = np.arange(self.pop_size) % self.parent_size
            self.points[:] = self.parents[:, idx, :]

        self._crossover()
        self._mutate()
        self._preserve_elites()

        self._apply_bounds()
        self._scale_points()

    def _crossover(self):
        cx_func = crossover.cx_two_point if self.use_cx_two_point else crossover.cx_one_point
        crossover.crossover_population(
            points=self.points,
            crossover_prob=self.current_crossover_prob,
            cx_func=cx_func,
            rng=self.rng,
        )

    def _mutate(self):
        sigma_vals = self.current_mutation_sigma * self.mutation_scaler
        if self.is_continuous_space:
            if self.do_skew_mutation:
                mutation.mutate_skew_population_float(
                    points=self.points,
                    mutation_sigma=sigma_vals,
                    mutation_prob=self.current_mutation_prob,
                    mutation_alpha=self.mutation_alpha,
                    rng=self.rng,
                )
            else:
                mutation.mutate_gaussian_population_float(
                    points=self.points,
                    mutation_sigma=sigma_vals,
                    mutation_prob=self.current_mutation_prob,
                    rng=self.rng,
                )
        else:
            if self.do_skew_mutation:
                mutation.mutate_skew_population_mixed(
                    points=self.points,
                    mutation_sigma=sigma_vals,
                    mutation_prob=self.current_mutation_prob,
                    mutation_alpha=self.mutation_alpha,
                    rng=self.rng,
                    integrality=self.integrality,
                    booleanality=self.booleanality,
                )
            else:
                mutation.mutate_gaussian_population_mixed(
                    points=self.points,
                    mutation_sigma=sigma_vals,
                    mutation_prob=self.current_mutation_prob,
                    rng=self.rng,
                    integrality=self.integrality,
                    booleanality=self.booleanality,
                )

    def _preserve_elites(self):
        self.points[0, 0, :] = self.optima_points[0]
        if not self.niche_elitism:
            return
        for i in range(1, self.num_niches):
            if self.optima_noptimal_mask[i]:
                self.points[i, 0, :] = self.optima_points[i]
                if self.niche_types[i] == 1 and self.pop_size > 1:
                    self.points[i, 1, :] = self.extrema_points[i]
            else:
                self.points[i, 0, :] = self.optima_points[0]

    # =====================================================================
    # Optima, Fitness & Diversity Tracking
    # =====================================================================

    def _set_optimum(self, target_niche: int, source_niche: int, source_ind: int):
        """Copies an individual's state into the optima history arrays."""
        self.optima_points[target_niche, :] = self.points[source_niche, source_ind]
        self.optima_scaled_points[target_niche, :] = self.scaled_points[source_niche, source_ind]
        self.optima_raw_objectives[target_niche] = self.raw_objectives[source_niche, source_ind]
        self.optima_violations[target_niche] = self.violations[source_niche, source_ind]
        self.optima_penalized_objectives[target_niche] = self.penalized_objectives[source_niche, source_ind]
        self.optima_fitnesses[target_niche] = self.fitnesses[source_niche, source_ind]
        self.optima_noptimal_mask[target_niche] = self.noptimal_mask[source_niche, source_ind]

    def _set_extremum(self, target_niche: int, source_niche: int, source_ind: int):
        """Copies an individual's state into the strict extrema history arrays."""
        self.extrema_points[target_niche, :] = self.points[source_niche, source_ind]
        self.extrema_scaled_points[target_niche, :] = self.scaled_points[source_niche, source_ind]
        self.extrema_raw_objectives[target_niche] = self.raw_objectives[source_niche, source_ind]
        self.extrema_violations[target_niche] = self.violations[source_niche, source_ind]
        self.extrema_penalized_objectives[target_niche] = self.penalized_objectives[source_niche, source_ind]
        self.extrema_noptimal_mask[target_niche] = self.noptimal_mask[source_niche, source_ind]

    def _copy_extremum_to_optimum(self, niche: int):
        """Sets a niche's reported noptimum to its strict extremum."""
        self.optima_points[niche, :] = self.extrema_points[niche]
        self.optima_scaled_points[niche, :] = self.extrema_scaled_points[niche]
        self.optima_raw_objectives[niche] = self.extrema_raw_objectives[niche]
        self.optima_violations[niche] = self.extrema_violations[niche]
        self.optima_penalized_objectives[niche] = self.extrema_penalized_objectives[niche]
        self.optima_fitnesses[niche] = npfloat(0.0)
        self.optima_noptimal_mask[niche] = self.extrema_noptimal_mask[niche]

    def track_optima(self):
        self._update_feasible_mask()
        self._track_global_optimum()
        self._update_noptimal_threshold()
        self._update_noptimal_mask()
        self.feasible_mask &= self.noptimal_mask

        self._track_extrema_niches()
        self._track_diversity_niches()

    def _track_global_optimum(self):
        if self.feasible_mask.any():
            sentinel = -np.inf if self.maximize else np.inf
            masked = np.where(self.feasible_mask, self.penalized_objectives, sentinel)
            flat_idx = int(np.argmax(masked) if self.maximize else np.argmin(masked))
            gi, gj = divmod(flat_idx, self.pop_size)
            best_val = self.penalized_objectives[gi, gj]
            incumbent = self.optima_penalized_objectives[0]
            if (best_val > incumbent) if self.maximize else (best_val < incumbent):
                self._set_optimum(0, gi, gj)
                self.optima_noptimal_mask[0] = True
        else:
            flat_idx = int(
                np.argmax(self.penalized_objectives)
                if self.maximize
                else np.argmin(self.penalized_objectives)
            )
            gi, gj = divmod(flat_idx, self.pop_size)
            self._set_optimum(0, gi, gj)
            self.optima_noptimal_mask[0] = True

        self.current_optimum = self.optima_penalized_objectives[0]

    def _track_extrema_niches(self):
        sentinel = npfloat(-np.inf if self.maximize else np.inf)
        c_opt = npfloat(self.current_optimum)
        c_span = npfloat(
            (c_opt - self.noptimal_threshold) if self.maximize else (self.noptimal_threshold - c_opt)
        )

        for i in range(1, self.num_niches):
            if self.niche_types[i] != 1:
                continue

            direction = self.niche_directions[i]

            ext_valid = bool(
                self.extrema_noptimal_mask[i]
                and self.extrema_violations[i] == 0.0
                and (
                    self.extrema_penalized_objectives[i] >= self.noptimal_threshold
                    if self.maximize
                    else self.extrema_penalized_objectives[i] <= self.noptimal_threshold
                )
            )
            ext_val = npfloat(np.dot(self.extrema_scaled_points[i], direction) if ext_valid else 0.0)
            ext_obj = npfloat(self.extrema_penalized_objectives[i] if ext_valid else sentinel)

            has_true, _, _, true_gi, true_gj = _find_true_extremum_njit(
                self.scaled_points,
                self.penalized_objectives,
                self.feasible_mask,
                self.noptimal_mask,
                direction,
                self.maximize,
                ext_valid,
                ext_val,
                ext_obj,
            )

            if not has_true:
                best_j = int(
                    np.argmax(self.penalized_objectives[i])
                    if self.maximize
                    else np.argmin(self.penalized_objectives[i])
                )
                self._set_extremum(i, i, best_j)
                self.extrema_noptimal_mask[i] = False
                self._set_optimum(i, i, best_j)
                self.optima_noptimal_mask[i] = False
                continue

            if true_gi != -1:
                self._set_extremum(i, true_gi, true_gj)
            self.extrema_noptimal_mask[i] = True

            # Choose reported noptimum as the Pareto knee (min x_norm + c_norm to utopia)
            x_ext = npfloat(np.dot(self.extrema_scaled_points[i], direction))
            x_opt = npfloat(np.dot(self.optima_scaled_points[0], direction))
            x_span = npfloat(x_ext - x_opt)

            if x_span <= npfloat(0.0) or c_span <= npfloat(0.0):
                self._copy_extremum_to_optimum(i)
                continue

            c_ext = npfloat(self.extrema_penalized_objectives[i])
            best_score = npfloat(max(0.0, ((c_opt - c_ext) if self.maximize else (c_ext - c_opt)) / c_span))
            best_x_norm = npfloat(0.0)
            inc_knee_wins = False

            inc_valid = bool(
                self.optima_noptimal_mask[i]
                and self.optima_violations[i] == 0.0
                and (
                    self.optima_penalized_objectives[i] >= self.noptimal_threshold
                    if self.maximize
                    else self.optima_penalized_objectives[i] <= self.noptimal_threshold
                )
            )
            if inc_valid:
                inc_x = npfloat(np.dot(self.optima_scaled_points[i], direction))
                inc_c = npfloat(self.optima_penalized_objectives[i])
                inc_x_norm = npfloat(max(0.0, (x_ext - inc_x) / x_span))
                inc_c_norm = npfloat(max(0.0, ((c_opt - inc_c) if self.maximize else (inc_c - c_opt)) / c_span))
                inc_score = npfloat(inc_x_norm + inc_c_norm)
                if inc_score < best_score or (inc_score == best_score and inc_x_norm < best_x_norm):
                    best_score = inc_score
                    best_x_norm = inc_x_norm
                    inc_knee_wins = True

            knee_gi, knee_gj = _find_pareto_knee_njit(
                self.scaled_points,
                self.penalized_objectives,
                self.feasible_mask,
                self.noptimal_mask,
                direction,
                self.maximize,
                x_ext,
                x_span,
                c_opt,
                c_span,
                best_score,
                best_x_norm,
            )

            if knee_gi != -1:
                self._set_optimum(i, knee_gi, knee_gj)
                self.optima_noptimal_mask[i] = True
            elif inc_knee_wins:
                self.optima_noptimal_mask[i] = True
            else:
                self._copy_extremum_to_optimum(i)

    def _track_diversity_niches(self):
        for i in range(1, self.num_niches):
            if self.niche_types[i] != 2:
                continue
            best_j = _find_best_diversity_in_niche_njit(
                self.scaled_points[i],
                self.fitnesses[i],
                self.penalized_objectives[i],
                self.feasible_mask[i],
                self.optima_scaled_points,
                self.optima_noptimal_mask,
                self.maximize,
                i,
            )
            self._set_optimum(i, i, best_j)

    def evaluate_fitness(self):
        """Calculates niche-repulsion fitness for each individual."""
        if self.num_niches <= 1:
            return

        self._find_scaled_centroids()
        if self.fitness_method == 0:
            fitness.evaluate_fitness_angular(
                self.fitnesses,
                self.scaled_points,
                self.scaled_centroids,
                self.raw_objectives,
                self.objective_scaler,
                self.include_obj_in_fitness,
            )
        else:
            fitness.evaluate_fitness_distance(
                self.fitnesses,
                self.scaled_points,
                self.scaled_centroids,
                self.raw_objectives,
                self.objective_scaler,
                self.fitness_method,
                self.include_obj_in_fitness,
            )

    def evaluate_diversity(self):
        """Calculates diversity metrics (VESA, Shannon index, fitness stats) for the population."""
        scaled_nopt_points = self.optima_scaled_points[self.optima_noptimal_mask]

        if scaled_nopt_points.shape[0] >= 2:
            self.vesa = npfloat(
                diversity.volume_estimation_by_shadow_addition(
                    scaled_nopt_points, np.ones(scaled_nopt_points.shape[0], dtype=np.bool_)
                )
            )
        else:
            self.vesa = npfloat(0.0)

        if scaled_nopt_points.shape[0] >= 1:
            if self.scaling_in_obj_func:
                self.scaled_lower_bounds[:] = self.scaled_points.min(axis=(0, 1))
                self.scaled_upper_bounds[:] = self.scaled_points.max(axis=(0, 1))
            self.shannon = npfloat(
                diversity.mean_of_shannon_of_projections(
                    scaled_nopt_points,
                    self.scaled_lower_bounds,
                    self.scaled_upper_bounds,
                )
            )
        else:
            self.shannon = npfloat(0.0)

        if self.fitnesses.size > 0:
            self.stds = diversity.std(self.fitnesses, self.noptimal_mask)
            self.variances = diversity.var(self.fitnesses, self.noptimal_mask)
            self.mean_fitness = npfloat(diversity.mean_of_fitness(self.fitnesses, self.noptimal_mask))
        else:
            self.stds = np.full(self.num_niches, np.inf, dtype=npfloat)
            self.variances = np.full(self.num_niches, np.inf, dtype=npfloat)
            self.mean_fitness = npfloat(0.0)

    # =====================================================================
    # Internal Array & Scaling Helpers
    # =====================================================================

    def dither_probabilities(self):
        self.current_mutation_prob = npfloat(self.rng.uniform(self.mutation_prob[0], self.mutation_prob[1]))
        self.current_mutation_sigma = npfloat(
            np.exp(self.rng.uniform(self.log_mutation_sigma[0], self.log_mutation_sigma[1]))
        )
        self.current_crossover_prob = npfloat(self.rng.uniform(self.crossover_prob[0], self.crossover_prob[1]))

    def _apply_bounds(self):
        """Clips population points in-place to stay within variable bounds."""
        np.clip(self.points, self.lower_bounds, self.upper_bounds, out=self.points)

    def _apply_integrality(self):
        """Rounds decision variables flagged as integer in-place."""
        if self.is_continuous_space:
            return
        for k in np.flatnonzero(self.integrality):
            np.round(self.points[:, :, k], out=self.points[:, :, k])

    def _resize_niche_size(self, new_niche_size: int):
        if new_niche_size == self.num_niches:
            return
        if new_niche_size < self.num_niches:
            raise ValueError(f"Cannot shrink num_niches from {self.num_niches} to {new_niche_size}")

        for attr in self._NICHE_ARRAYS:
            setattr(self, attr, _grow_axis0(getattr(self, attr), new_niche_size))

        self.num_niches = int(new_niche_size)

    def _resize_pop_size(self, new_pop_size: int):
        if new_pop_size == self.pop_size:
            return

        if new_pop_size > self.pop_size:
            idx = np.arange(new_pop_size) % self.pop_size
            for attr in self._POP_ARRAYS:
                arr = getattr(self, attr)
                setattr(self, attr, np.ascontiguousarray(arr[:, idx]))
        else:
            keep = np.empty((self.num_niches, new_pop_size), dtype=npintp)
            for i in range(self.num_niches):
                self._generate_selection_indices(i, keep[i])
            niche_idx = np.arange(self.num_niches)[:, None]
            for attr in self._POP_ARRAYS:
                arr = getattr(self, attr)
                setattr(self, attr, np.ascontiguousarray(arr[niche_idx, keep]))

        self.pop_size = int(new_pop_size)

    def _resize_parent_size(self, new_parent_size: int):
        if new_parent_size == self.parent_size:
            return
        if self.parent_size > 0 and new_parent_size > 0:
            idx = np.arange(new_parent_size) % self.parent_size
            self.parents = np.ascontiguousarray(self.parents[:, idx, :])
        else:
            self.parents = np.empty((self.num_niches, new_parent_size, self.ndim), dtype=npfloat)
        self.parent_size = int(new_parent_size)
        self.parent_indices = np.empty(self.parent_size, dtype=npintp)

    def _allocate_scaled_arrays(self):
        self.scaled_points = np.zeros((self.num_niches, self.pop_size, self.scaled_ndim), dtype=npfloat)
        self.optima_scaled_points = np.zeros((self.num_niches, self.scaled_ndim), dtype=npfloat)
        self.extrema_scaled_points = np.zeros((self.num_niches, self.scaled_ndim), dtype=npfloat)
        centroid_cols = self.scaled_ndim + (1 if self.include_obj_in_fitness else 0)
        self.scaled_centroids = np.zeros((self.num_niches, centroid_cols), dtype=npfloat)
        self.scaled_lower_bounds = np.zeros(self.scaled_ndim, dtype=npfloat)
        self.scaled_upper_bounds = np.zeros(self.scaled_ndim, dtype=npfloat)
        if self.niche_directions.shape != (self.num_niches, self.scaled_ndim):
            self.niche_directions = np.zeros((self.num_niches, self.scaled_ndim), dtype=npfloat)

    def _find_scaled_centroids(self):
        """Calculates the geometric centroid of each niche in scaled space."""
        self.scaled_centroids[:, : self.scaled_ndim] = self.scaled_points.mean(axis=1)
        if self.include_obj_in_fitness:
            self.scaled_centroids[:, self.scaled_ndim] = self.raw_objectives.mean(axis=1) * self.objective_scaler

        if self.fitness_method == 0:
            self.scaled_centroids[0, : self.scaled_ndim] = self.optima_scaled_points[0]
            if self.include_obj_in_fitness:
                self.scaled_centroids[0, self.scaled_ndim] = self.optima_raw_objectives[0] * self.objective_scaler

    def _scale_points(self):
        """Projects points into the scaled evaluation space defined by space_scaler."""
        if self.scaling_in_obj_func:
            return
        if self.space_scaler.shape[0] == 1:
            np.multiply(self.points, self.space_scaler, out=self.scaled_points)
        else:
            np.matmul(self.points, self.space_scaler, out=self.scaled_points)

    def _rescale_bounds(self):
        if self.space_scaler.shape[0] == 1:
            self.scaled_lower_bounds[:] = self.lower_bounds * self.space_scaler[0]
            self.scaled_upper_bounds[:] = self.upper_bounds * self.space_scaler[0]
        else:
            pos = np.maximum(self.space_scaler, 0.0)
            neg = np.minimum(self.space_scaler, 0.0)
            self.scaled_lower_bounds[:] = self.lower_bounds @ pos + self.upper_bounds @ neg
            self.scaled_upper_bounds[:] = self.upper_bounds @ pos + self.lower_bounds @ neg

    def _update_noptimal_mask(self):
        if self.maximize:
            np.greater_equal(self.penalized_objectives, self.noptimal_threshold, out=self.noptimal_mask)
        else:
            np.less_equal(self.penalized_objectives, self.noptimal_threshold, out=self.noptimal_mask)

    def _update_noptimal_threshold(self):
        margin = abs(self.current_optimum) * self.noptimal_rel + self.noptimal_abs
        self.noptimal_threshold = npfloat(
            self.current_optimum - margin if self.maximize else self.current_optimum + margin
        )

    def _update_feasible_mask(self):
        np.equal(self.violations, 0.0, out=self.feasible_mask)


# =====================================================================
# Module Helpers & @njit Pseudo-Methods
# =====================================================================


def _grow_axis0(arr: np.ndarray, new_size: int, fill_value=0) -> np.ndarray:
    new_arr = np.full((new_size,) + arr.shape[1:], fill_value, dtype=arr.dtype)
    new_arr[: arr.shape[0]] = arr
    return new_arr


@njit(inline="always")
def _dot_njit(a, b):
    total = npfloat(0.0)
    for k in range(a.shape[0]):
        total += a[k] * b[k]
    return total


@njit
def _find_true_extremum_njit(
    scaled_points,
    penalized_objectives,
    feasible_mask,
    noptimal_mask,
    direction,
    maximize,
    has_true,
    true_val,
    true_obj,
):
    """Scans the full population for the strict true directional extremum among feasible n-optimal points."""
    true_gi, true_gj = -1, -1
    num_niches, pop_size, _ = scaled_points.shape
    for gi in range(num_niches):
        for gj in range(pop_size):
            if feasible_mask[gi, gj] and noptimal_mask[gi, gj]:
                val = _dot_njit(scaled_points[gi, gj], direction)
                obj = penalized_objectives[gi, gj]
                if not has_true:
                    true_val, true_obj, true_gi, true_gj = val, obj, gi, gj
                    has_true = True
                elif val > true_val:
                    true_val, true_obj, true_gi, true_gj = val, obj, gi, gj
                elif val == true_val:
                    if (maximize and obj > true_obj) or (not maximize and obj < true_obj):
                        true_obj, true_gi, true_gj = obj, gi, gj
    return has_true, true_val, true_obj, true_gi, true_gj


@njit
def _find_pareto_knee_njit(
    scaled_points,
    penalized_objectives,
    feasible_mask,
    noptimal_mask,
    direction,
    maximize,
    x_ext,
    x_span,
    c_opt,
    c_span,
    best_score,
    best_x_norm,
):
    """Finds the feasible n-optimal point minimizing normalized L1 distance (x_norm + c_norm) to utopia."""
    knee_gi, knee_gj = -1, -1
    zero = npfloat(0.0)
    num_niches, pop_size, _ = scaled_points.shape
    for gi in range(num_niches):
        for gj in range(pop_size):
            if feasible_mask[gi, gj] and noptimal_mask[gi, gj]:
                val = _dot_njit(scaled_points[gi, gj], direction)
                obj = penalized_objectives[gi, gj]
                x_norm = (x_ext - val) / x_span
                if x_norm < zero:
                    x_norm = zero
                c_norm = ((c_opt - obj) if maximize else (obj - c_opt)) / c_span
                if c_norm < zero:
                    c_norm = zero
                score = x_norm + c_norm
                if score < best_score or (score == best_score and x_norm < best_x_norm):
                    best_score = score
                    best_x_norm = x_norm
                    knee_gi, knee_gj = gi, gj
    return knee_gi, knee_gj


@njit
def _find_best_diversity_in_niche_njit(
    niche_scaled_points,
    niche_fitnesses,
    niche_penalized_objectives,
    niche_feasible_mask,
    optima_scaled_points,
    optima_noptimal_mask,
    maximize,
    niche_idx,
):
    """
    Picks the representative individual index for a diversity niche:
    1) best fitness among feasible, n-optimal, non-duplicate points (vs. niche 0 and preceding n-optimal niches)
    2) fallback to best feasible & n-optimal if all are duplicates
    3) fallback to best penalized objective
    """
    pop_size = niche_scaled_points.shape[0]
    candidate_mask = np.empty(pop_size, dtype=np.bool_)
    n_valid = 0

    for j in range(pop_size):
        if not niche_feasible_mask[j]:
            candidate_mask[j] = False
            continue

        is_dup = selection.is_duplicate_point(niche_scaled_points[j], optima_scaled_points[0])
        if not is_dup:
            for c in range(1, niche_idx):
                if optima_noptimal_mask[c]:
                    if selection.is_duplicate_point(niche_scaled_points[j], optima_scaled_points[c]):
                        is_dup = True
                        break

        candidate_mask[j] = not is_dup
        if not is_dup:
            n_valid += 1

    if n_valid >= 1:
        return utils.argmax_with_mask(niche_fitnesses, candidate_mask)
    if niche_feasible_mask.sum() >= 1:
        return utils.argmax_with_mask(niche_fitnesses, niche_feasible_mask)
    return utils.argm(niche_penalized_objectives, maximize)


def load_problem_to_population(
    population: Population,
    problem: OptimizationProblem,
) -> None:
    population.integrality = problem.integrality
    population.booleanality = problem.booleanality
    population.maximize = problem.maximize
    population.scaling_in_obj_func = problem.return_scaled
    population.lower_bounds = problem.lower_bounds
    population.upper_bounds = problem.upper_bounds

    if problem.return_scaled and problem.scaled_ndim != population.scaled_ndim:
        population.scaled_ndim = int(problem.scaled_ndim)
        population._allocate_scaled_arrays()

    population.is_continuous_space = bool(population.integrality.sum() == 0)
    population.problem_loaded = True
