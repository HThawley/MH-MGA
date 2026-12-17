import numpy as np
from pathlib import Path
from csv import writer
from shutil import copyfile
from os import remove
from os.path import exists
from collections.abc import Collection

from mga.metrics import diversity
from mga.directions import direction_to_axis


def _extrema_scalar_value(scaled_point: np.ndarray, direction: np.ndarray, dim_k: int) -> float:
    """Returns coordinate value for axis-aligned extrema (backwards-compatible) or dot projection."""
    if dim_k >= 0:
        return float(scaled_point[dim_k])
    return float(np.dot(scaled_point, direction))


def _format_direction(direction: np.ndarray) -> str:
    return ";".join(f"{float(v):.6g}" for v in direction)


class FilePrinter:
    """
    Handles writing data to a file with buffering and safe-saving.
    It writes to a temporary file first and then replaces the original
    to prevent corruption during interruption.
    """

    def __init__(
        self,
        file_name: str,
        save_freq: int,
        header: Collection[str] = None,
        resume: bool = False,
        create_dir: bool = True,
        overwrite: bool = False,
    ):
        """
        Initializes the FilePrinter.
        """
        self.file_name = file_name
        self.temp_file_path = "-temp.".join(self.file_name.split("."))
        self.save_freq = save_freq
        self.header = header
        self.resume = resume
        self.create_dir = create_dir
        self.overwrite = overwrite or (save_freq < 0 and not resume)
        self._initialized = False
        self.call_count = 0
        self.buffer = []

    def __call__(self, data_rows: list[list]):
        """
        Adds data to the buffer and writes it out if the save frequency is met.
        """
        self.call_count += 1
        self.buffer.extend(data_rows)

        if (self.save_freq > 0) and (self.call_count % self.save_freq == 0):
            self._flush()

    def _print(self):
        """
        Appends the buffered data to the temporary file.
        """
        with open(self.temp_file_path, "a", newline="") as f:
            csv_writer = writer(f)
            csv_writer.writerows(self.buffer)

    def _copy_and_replace(self):
        """
        Copies the main file to a temp file, appends, and copies back.
        """
        try:
            if exists(self.file_name):
                copyfile(self.file_name, self.temp_file_path)
            self._print()
            copyfile(self.temp_file_path, self.file_name)
        finally:
            if exists(self.temp_file_path):
                remove(self.temp_file_path)

    def _write_fresh(self):
        """
        Writes header and buffered data to a temporary file and replaces the target file.
        """
        p = Path(self.file_name)
        if self.create_dir:
            p.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(self.temp_file_path, "w", newline="") as f:
                csv_writer = writer(f)
                if self.header is not None:
                    csv_writer.writerow(self.header)
                csv_writer.writerows(self.buffer)
            copyfile(self.temp_file_path, self.file_name)
        finally:
            if exists(self.temp_file_path):
                remove(self.temp_file_path)

    def _flush(self):
        """
        Writes any buffered data to the file.
        """
        if self.buffer:
            print("\rWriting logs to disk... Do not interrupt.", end="")
            if self.overwrite:
                self._write_fresh()
                self._initialized = True
            else:
                if not self._initialized:
                    if not self.resume or not exists(self.file_name):
                        self._create_file(self.header, self.create_dir)
                    self._initialized = True
                self._copy_and_replace()
            print("\r" + " " * 50, end="\r")
            self.buffer = []

    def _create_file(self, header: Collection[str], create_dir: bool):
        """
        Creates a new, empty log file with an optional header.
        """
        p = Path(self.file_name)
        if create_dir:
            p.parent.mkdir(parents=True, exist_ok=True)

        with open(self.file_name, "w", newline="") as f:
            if header is not None:
                writer(f).writerow(header)


class Logger:
    """
    Manages all logging activities for the MGA run.
    It uses multiple FilePrinter instances to log various metrics.
    """

    def __init__(
        self,
        file_prefix: str,
        save_freq: int,
        resume: bool = False,
        detailed: bool = True,
        ndim: int = 0,
        create_dir: bool = True,
    ):
        """
        Initializes all necessary FilePrinters for logging.
        """
        self.detailed = detailed

        self.niche_metrics_printer = FilePrinter(
            file_name=f"{file_prefix}-niche_metrics.csv",
            save_freq=save_freq,
            header=["iter", "niche_id", "objective", "penalties", "noptimal", "fitness"],
            resume=resume,
            create_dir=create_dir,
        )

        self.diversity_printer = FilePrinter(
            file_name=f"{file_prefix}-diversity.csv",
            save_freq=save_freq,
            header=[
                "iter", "VESA", "shannon",
                "mean_std_fit", "min_std_fit", "max_std_fit",
                "mean_var_fit", "min_var_fit", "max_var_fit",
                "sum_fit", "mean_fit",
            ],
            resume=resume,
            create_dir=create_dir,
        )

        self.extrema_printer = FilePrinter(
            file_name=f"{file_prefix}-extrema_tracking.csv",
            save_freq=save_freq,
            header=[
                "iter", "niche_id", "dim_k", "is_min",
                "extremum", "knee", "optimum_ref",
                "extremum_obj", "knee_obj", "optimal_obj",
            ],
            resume=resume,
            create_dir=create_dir,
        )

        x_cols = [f"x_{i}" for i in range(ndim)] if ndim > 0 else ["..."]

        if self.detailed:
            self.noptima_history_printer = FilePrinter(
                file_name=f"{file_prefix}-noptima_history.csv",
                save_freq=save_freq,
                header=["iter", "niche_id", "objective", "penalties", "noptimal", "fitness"] + x_cols,
                resume=resume,
                create_dir=create_dir,
            )

            self.extrema_history_printer = FilePrinter(
                file_name=f"{file_prefix}-extrema_history.csv",
                save_freq=save_freq,
                header=["iter", "niche_id", "dim_k", "is_min", "extremum", "objective", "penalties", "noptimal"]
                + x_cols,
                resume=resume,
                create_dir=create_dir,
            )

        self.noptima_printer = FilePrinter(
            file_name=f"{file_prefix}-noptima.csv",
            save_freq=-1,  # Only writes once at the end
            header=["niche_id", "objective", "penalties", "noptimal", "fitness"] + x_cols,
            resume=False,  # Always overwrite final results
            create_dir=create_dir,
        )

        self.extrema_results_printer = FilePrinter(
            file_name=f"{file_prefix}-extrema.csv",
            save_freq=-1,  # Only writes once at the end
            header=["niche_id", "dim_k", "is_min", "extremum", "objective", "penalties", "noptimal"] + x_cols,
            resume=False,  # Always overwrite final results
            create_dir=create_dir,
        )

        self.pareto_fronts_printer = FilePrinter(
            file_name=f"{file_prefix}-pareto_fronts.csv",
            save_freq=-1,  # Only writes once at the end
            header=[
                "niche_id", "dim_k", "is_min", "front_idx",
                "extremum_val", "objective", "penalties", "is_extremum", "is_knee",
            ] + x_cols,
            resume=False,  # Always overwrite final results
            create_dir=create_dir,
        )

        self.niche_metadata_printer = FilePrinter(
            file_name=f"{file_prefix}-niche_metadata.csv",
            save_freq=-1,  # Only writes once at the end
            header=["niche_id", "niche_type", "dim_k", "is_min", "direction"],
            resume=False,  # Always overwrite final results
            create_dir=create_dir,
        )

    def log_iteration(self, iteration: int, population):
        """
        Logs all relevant data for the current iteration.
        """
        metrics_data = [
            [
                iteration,
                f"nopt{i}" if i > 0 else "optimum",
                population.optima_raw_objectives[i],
                population.optima_violations[i] * population.violation_factor,
                int(population.optima_noptimal_mask[i]),
                population.optima_fitnesses[i],
            ]
            for i in range(population.num_niches)
        ]
        self.niche_metrics_printer(metrics_data)

        # Log diversity metrics
        diversity_row = self._calculate_diversity_metrics(iteration, population)
        self.diversity_printer([diversity_row])

        # Log Extrema Ratchet Metrics
        extrema_data = []
        for i in range(1, population.num_niches):
            if population.niche_types[i] == 1:
                direction = population.niche_directions[i]
                dim_k, is_min = direction_to_axis(direction)
                extrema_data.append([
                    iteration,
                    f"nopt{i}",
                    dim_k,
                    int(is_min),
                    _extrema_scalar_value(population.extrema_scaled_points[i], direction, dim_k),
                    _extrema_scalar_value(population.optima_scaled_points[i], direction, dim_k),
                    _extrema_scalar_value(population.optima_scaled_points[0], direction, dim_k),
                    population.extrema_penalized_objectives[i],
                    population.optima_penalized_objectives[i],
                    population.optima_penalized_objectives[0],
                ])
        if extrema_data:
            self.extrema_printer(extrema_data)

        # Log detailed coordinate history of n-optima (knee points) and strict extrema
        if self.detailed:
            noptima_hist = [
                [
                    iteration,
                    f"nopt{i}" if i > 0 else "optimum",
                    population.optima_raw_objectives[i],
                    population.optima_violations[i] * population.violation_factor,
                    int(population.optima_noptimal_mask[i]),
                    population.optima_fitnesses[i],
                ] + population.optima_points[i].tolist()
                for i in range(population.num_niches)
            ]
            self.noptima_history_printer(noptima_hist)

            extrema_hist = []
            for i in range(1, population.num_niches):
                if population.niche_types[i] == 1:
                    direction = population.niche_directions[i]
                    dim_k, is_min = direction_to_axis(direction)
                    extrema_hist.append([
                        iteration,
                        f"nopt{i}",
                        dim_k,
                        int(is_min),
                        _extrema_scalar_value(population.extrema_scaled_points[i], direction, dim_k),
                        population.extrema_raw_objectives[i],
                        population.extrema_violations[i] * population.violation_factor,
                        int(population.extrema_noptimal_mask[i]),
                    ] + population.extrema_points[i].tolist())
            if extrema_hist:
                self.extrema_history_printer(extrema_hist)

    def finalize(self, population):
        """
        Writes the final summary of n-optima and flushes all log files.
        """
        print("Finalizing logs...", end="")
        # Write final n-optima data
        niche_names = [f"nopt{i}" if i > 0 else "optimum" for i in range(len(population.optima_points))]
        final_data = np.vstack(
            [
                niche_names,
                population.optima_raw_objectives,
                population.optima_violations * population.violation_factor,
                population.optima_noptimal_mask.astype(int),
                population.optima_fitnesses,
                population.optima_points.T,
            ]
        ).T.tolist()
        self.noptima_printer(final_data)

        # Write final identified extrema (strict extremum tie-broken by objective)
        extrema_rows = []
        for i in range(1, population.num_niches):
            if population.niche_types[i] == 1:
                direction = population.niche_directions[i]
                dim_k, is_min = direction_to_axis(direction)
                extrema_rows.append([
                    f"nopt{i}",
                    dim_k,
                    int(is_min),
                    _extrema_scalar_value(population.extrema_scaled_points[i], direction, dim_k),
                    population.extrema_raw_objectives[i],
                    population.extrema_violations[i] * population.violation_factor,
                    int(population.extrema_noptimal_mask[i]),
                ] + population.extrema_points[i].tolist())
        if extrema_rows:
            self.extrema_results_printer(extrema_rows)

        # Write 0th Pareto fronts for extrema niches and niche metadata lookup
        pareto_rows = _extract_pareto_front_rows(population)
        if pareto_rows:
            self.pareto_fronts_printer(pareto_rows)

        metadata_rows = []
        for i in range(population.num_niches):
            if population.niche_types[i] == 1:
                direction = population.niche_directions[i]
                dim_k, is_min = direction_to_axis(direction)
                metadata_rows.append([
                    f"nopt{i}",
                    _NICHE_TYPE_NAMES.get(int(population.niche_types[i]), "unknown"),
                    dim_k,
                    int(is_min),
                    _format_direction(direction),
                ])
            else:
                metadata_rows.append([
                    f"nopt{i}" if i > 0 else "optimum",
                    _NICHE_TYPE_NAMES.get(int(population.niche_types[i]), "unknown"),
                    "",
                    "",
                    "",
                ])
        self.niche_metadata_printer(metadata_rows)

        # Flush all remaining data in buffers
        self.niche_metrics_printer._flush()
        self.diversity_printer._flush()
        self.extrema_printer._flush()
        if self.detailed:
            self.noptima_history_printer._flush()
            self.extrema_history_printer._flush()
        self.noptima_printer._flush()
        self.extrema_results_printer._flush()
        self.pareto_fronts_printer._flush()
        self.niche_metadata_printer._flush()
        print("Logging complete.")

    def _calculate_diversity_metrics(self, iteration: int, population) -> list:
        return [
            iteration,
            population.vesa,
            population.shannon,
            np.mean(population.stds) if population.stds.size > 0 else 0.0,
            np.min(population.stds) if population.stds.size > 0 else 0.0,
            np.max(population.stds) if population.stds.size > 0 else 0.0,
            np.mean(population.variances) if population.variances.size > 0 else 0.0,
            np.min(population.variances) if population.variances.size > 0 else 0.0,
            np.max(population.variances) if population.variances.size > 0 else 0.0,
            diversity.sum_of_fitness(population.fitnesses, population.noptimal_mask),
            population.mean_fitness,
        ]


_NICHE_TYPE_NAMES = {0: "optimal", 1: "extreme", 2: "diverse"}


def _extract_pareto_front_rows(population) -> list[list]:
    """Builds 0th Pareto front rows across all feasible n-optimal points for each extrema niche."""
    rows = []
    valid_mask = population.feasible_mask & population.noptimal_mask
    pop_gi, pop_gj = np.nonzero(valid_mask)
    pop_scaled = population.scaled_points[pop_gi, pop_gj]
    pop_points = population.points[pop_gi, pop_gj]
    pop_raw = population.raw_objectives[pop_gi, pop_gj]
    pop_pen = population.violations[pop_gi, pop_gj] * population.violation_factor
    pop_obj = population.penalized_objectives[pop_gi, pop_gj]

    for i in range(1, population.num_niches):
        if population.niche_types[i] != 1:
            continue
        direction = population.niche_directions[i]
        dim_k, is_min = direction_to_axis(direction)

        pop_proj = pop_scaled @ direction if len(pop_gi) > 0 else np.empty(0, dtype=float)
        candidates = [
            (
                float(pop_proj[idx]),
                _extrema_scalar_value(pop_scaled[idx], direction, dim_k),
                float(pop_obj[idx]),
                float(pop_raw[idx]),
                float(pop_pen[idx]),
                pop_points[idx],
            )
            for idx in range(len(pop_gi))
        ]
        if population.optima_noptimal_mask[0] and population.optima_violations[0] == 0.0:
            candidates.append((
                float(np.dot(population.optima_scaled_points[0], direction)),
                _extrema_scalar_value(population.optima_scaled_points[0], direction, dim_k),
                float(population.optima_penalized_objectives[0]),
                float(population.optima_raw_objectives[0]),
                float(population.optima_violations[0] * population.violation_factor),
                population.optima_points[0],
            ))
        if population.extrema_noptimal_mask[i]:
            candidates.append((
                float(np.dot(population.extrema_scaled_points[i], direction)),
                _extrema_scalar_value(population.extrema_scaled_points[i], direction, dim_k),
                float(population.extrema_penalized_objectives[i]),
                float(population.extrema_raw_objectives[i]),
                float(population.extrema_violations[i] * population.violation_factor),
                population.extrema_points[i],
            ))
        if population.optima_noptimal_mask[i]:
            candidates.append((
                float(np.dot(population.optima_scaled_points[i], direction)),
                _extrema_scalar_value(population.optima_scaled_points[i], direction, dim_k),
                float(population.optima_penalized_objectives[i]),
                float(population.optima_raw_objectives[i]),
                float(population.optima_violations[i] * population.violation_factor),
                population.optima_points[i],
            ))

        if not candidates:
            continue

        candidates.sort(
            key=lambda c: (
                -c[0],
                -c[2] if population.maximize else c[2],
            )
        )
        ext_val = _extrema_scalar_value(population.extrema_scaled_points[i], direction, dim_k)
        ext_obj = float(population.extrema_penalized_objectives[i])
        knee_val = _extrema_scalar_value(population.optima_scaled_points[i], direction, dim_k)
        knee_obj = float(population.optima_penalized_objectives[i])

        best_c_key = np.inf
        front_idx = 0
        for _, x_val, obj_val, raw_val, pen_val, pt in candidates:
            c_key = -obj_val if population.maximize else obj_val
            if c_key < best_c_key:
                best_c_key = c_key
                rows.append([
                    f"nopt{i}",
                    dim_k,
                    int(is_min),
                    front_idx,
                    x_val,
                    raw_val,
                    pen_val,
                    int(x_val == ext_val and obj_val == ext_obj),
                    int(x_val == knee_val and obj_val == knee_obj),
                ] + pt.tolist())
                front_idx += 1

    return rows
