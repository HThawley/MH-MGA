import pytest
import numpy as np
from datetime import datetime

from mga.mhmga import MGAProblem
from mga.utils.logger import Logger
from mga.utils.typing import is_boolean, is_integer, is_float


def test_mga_init(mga_instance):
    """Tests MGAProblem initialization and default state."""
    assert isinstance(mga_instance.rng, np.random.Generator)
    assert is_boolean(mga_instance.stable_sort)
    assert mga_instance.stable_sort is True  # seeded in fixture
    assert mga_instance.logger is None
    assert mga_instance.population is None
    assert mga_instance.num_niches == 1
    assert mga_instance.niche_types == [0]
    assert is_integer(mga_instance.current_iter) and mga_instance.current_iter == 0
    assert isinstance(mga_instance.start_time, datetime)
    assert mga_instance._is_populated is False
    assert is_integer(mga_instance.pop_size)
    assert is_integer(mga_instance.champ_count)
    assert is_integer(mga_instance.elite_count)
    assert is_integer(mga_instance.tourn_count)
    assert is_integer(mga_instance.tourn_size)
    assert mga_instance.mutation_prob.shape == (2,)
    assert mga_instance.mutation_sigma.shape == (2,)
    assert mga_instance.crossover_prob.shape == (2,)
    assert is_float(mga_instance.noptimal_rel)
    assert is_float(mga_instance.noptimal_abs)
    assert mga_instance.hyperparameters_set is True


def test_mga_init_with_logger(mock_problem, tmp_path):
    """Tests initialization and cleanup of Logger via tmp_path."""
    prefix = str(tmp_path / "run")
    mga_prob = MGAProblem(problem=mock_problem, log_dir=prefix, log_freq=2, random_seed=1)
    assert isinstance(mga_prob.logger, Logger)
    mga_prob.add_niches(extrema_dims="all-min", diversity=2)
    mga_prob.update_hyperparameters(max_iter=3, pop_size=10)
    mga_prob.step()

    # Final-only files must not be created empty before finalize/get_results
    assert not (tmp_path / "run-noptima.csv").exists()
    assert not (tmp_path / "run-extrema.csv").exists()
    assert not (tmp_path / "run-pareto_fronts.csv").exists()
    assert not (tmp_path / "run-niche_metadata.csv").exists()

    mga_prob.get_results()

    assert (tmp_path / "run-niche_metrics.csv").exists()
    assert (tmp_path / "run-diversity.csv").exists()
    assert (tmp_path / "run-noptima_history.csv").exists()
    assert (tmp_path / "run-extrema_history.csv").exists()
    assert (tmp_path / "run-noptima.csv").exists()
    extrema_file = tmp_path / "run-extrema.csv"
    assert extrema_file.exists()
    lines = extrema_file.read_text().strip().splitlines()
    # Header + 1 row per extrema niche (mock_problem has scaled_ndim=3)
    assert len(lines) == 1 + 3

    pareto_file = tmp_path / "run-pareto_fronts.csv"
    assert pareto_file.exists()
    assert len(pareto_file.read_text().strip().splitlines()) >= 1 + 3

    meta_file = tmp_path / "run-niche_metadata.csv"
    assert meta_file.exists()
    meta_lines = meta_file.read_text().strip().splitlines()
    # Header + 1 optimal + 3 extrema + 2 diversity = 7 lines
    assert len(meta_lines) == 1 + 6
    assert meta_lines[1].startswith("optimum,optimal,")
    assert meta_lines[2].startswith("nopt1,extreme,")
    assert meta_lines[5].startswith("nopt4,diverse,")


def test_add_niches_extrema_and_diversity(mga_instance):
    """Tests niche allocation and deduplication before and after population."""
    mga_instance.add_niches(extrema_dims="all-min", diversity=2)
    assert mga_instance.num_niches == 1 + 3 + 2
    assert mga_instance.niche_types == [0, 1, 1, 1, 2, 2]

    # Duplicate extrema request should be ignored
    mga_instance.add_niches(extrema_dims="all-min")
    assert mga_instance.num_niches == 6

    # Run 1 step to populate, then dynamically add more niches
    mga_instance.update_hyperparameters(max_iter=1, pop_size=10)
    mga_instance.step()
    mga_instance.add_niches(extrema_dims="all-max", diversity=1)
    assert mga_instance.num_niches == 10
    assert mga_instance.population.num_niches == 10


def test_update_settings_and_guardrails(mga_instance):
    proj = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    mga_instance.update_settings(
        include_obj_in_fitness=True,
        fitness_method="angular",
        space_scaler=proj,
        objective_scaler=0.5,
    )
    assert mga_instance.scaled_ndim == 2
    assert mga_instance.fitness_method == "angular"
    assert mga_instance.fitness_method_int == 0

    # Changing scaled_ndim after allocating niches must raise ValueError
    mga_instance.add_niches(extrema_dims="all")
    with pytest.raises(ValueError, match="Cannot alter space_scaler dimensionality"):
        mga_instance.update_settings(space_scaler=None)

    with pytest.raises(ValueError, match="Unknown fitness method"):
        mga_instance.update_settings(fitness_method="chebyshev")


def test_hyperparameter_input_validation(mga_instance):
    with pytest.raises(TypeError, match="max_iter"):
        mga_instance.update_hyperparameters(max_iter=5.5)
    with pytest.raises(ValueError, match="max_iter"):
        mga_instance.update_hyperparameters(max_iter=0)

    with pytest.raises(TypeError, match="pop_size"):
        mga_instance.update_hyperparameters(pop_size=10.5)
    with pytest.raises(ValueError, match="pop_size"):
        mga_instance.update_hyperparameters(pop_size=1)

    with pytest.raises(TypeError, match="elite_count"):
        mga_instance.update_hyperparameters(elite_count="bad")
    with pytest.raises(ValueError, match="elite_count"):
        mga_instance.update_hyperparameters(elite_count=1.5)

    with pytest.raises(ValueError, match="tourn_size"):
        mga_instance.update_hyperparameters(pop_size=10, tourn_size=10)

    with pytest.raises(ValueError, match="niche_elitism"):
        mga_instance.update_hyperparameters(niche_elitism="invalid")

    with pytest.raises(ValueError, match="pop_size"):
        mga_instance.update_hyperparameters(pop_size=20, champ_count=5, elite_count=10, tourn_count=10)

    with pytest.raises(ValueError, match="only one"):
        mga_instance.update_hyperparameters(champ_count=-1, elite_count=-1, tourn_count=5)


def test_step_and_get_results(mga_instance):
    with pytest.raises(RuntimeError, match="not been run"):
        mga_instance.get_results()

    mga_instance.add_niches(extrema_dims="all", diversity=2)
    mga_instance.update_hyperparameters(max_iter=5, pop_size=12, noptimal_rel=0.15)
    mga_instance.step()

    assert mga_instance.current_iter == 5
    results = mga_instance.get_results()
    assert set(results.keys()) == {"optima", "fitness", "objective", "penalties", "noptimality"}
    assert results["optima"].shape == (mga_instance.num_niches, mga_instance.problem.ndim)
    assert np.array_equal(results["optima"], mga_instance.population.optima_points)
    assert np.array_equal(results["objective"], mga_instance.population.optima_raw_objectives)
    assert np.array_equal(results["noptimality"], mga_instance.population.optima_noptimal_mask)


def test_deterministic_reproducibility(mock_problem):
    outputs = []
    for _ in range(2):
        algo = MGAProblem(problem=mock_problem, random_seed=77)
        algo.add_niches(extrema_dims="all-min", diversity=2)
        algo.update_hyperparameters(max_iter=6, pop_size=15, noptimal_rel=0.1)
        algo.step()
        outputs.append(algo.get_results())

    assert np.allclose(outputs[0]["optima"], outputs[1]["optima"])
    assert np.allclose(outputs[0]["objective"], outputs[1]["objective"])


def test_inspect_recombination(mga_instance):
    pts = np.random.default_rng(0).random((10, 3))
    mga_instance.update_hyperparameters(pop_size=10, mutation_prob=0.5, mutation_sigma=0.1)
    out = mga_instance.inspect_recombination(pts, evaluate_offspring=True)

    assert out["parents_points"].shape == (10, 3)
    assert out["offspring_points"].shape == (10, 3)
    assert out["parents_objectives"].shape == (10,)
    assert out["offspring_objectives"].shape == (10,)
    assert not np.array_equal(out["parents_points"], out["offspring_points"])
