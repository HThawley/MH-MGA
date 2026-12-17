import numpy as np
import pytest

from mga.commons.types import npfloat, npint
from mga.directions import (
    axes_to_directions,
    deduplicate_directions,
    direction_to_axis,
    get_direction_generator,
    list_direction_generators,
    normalize_directions,
    register_direction_generator,
    resolve_directions,
)
from mga.mhmga import MGAProblem
from mga.problem_definition import OptimizationProblem
import mga.population as pp


def test_normalize_and_deduplicate_directions():
    raw = np.array([[3.0, 4.0], [6.0, 8.0], [-3.0, -4.0], [0.0, 2.0]], dtype=npfloat)
    unit = normalize_directions(raw, scaled_ndim=2)
    assert unit.shape == (4, 2)
    assert np.allclose(np.linalg.norm(unit, axis=1), 1.0)

    dedup = deduplicate_directions(unit)
    # [3, 4] and [6, 8] are collinear -> deduplicated; [-3, -4] is opposite -> kept
    assert dedup.shape == (3, 2)
    assert np.allclose(dedup[0], [0.6, 0.8])
    assert np.allclose(dedup[1], [-0.6, -0.8])
    assert np.allclose(dedup[2], [0.0, 1.0])

    # Zero vector must raise
    with pytest.raises(ValueError, match="non-zero"):
        normalize_directions(np.array([[0.0, 0.0]]), scaled_ndim=2)

    # Wrong dimensionality must raise
    with pytest.raises(ValueError, match="scaled_ndim=3"):
        normalize_directions(np.array([[1.0, 0.0]]), scaled_ndim=3)


def test_axes_roundtrip_and_general_direction_detection():
    dirs = axes_to_directions([0, 2, 1], [True, False, True], scaled_ndim=3)
    assert dirs.shape == (3, 3)
    assert direction_to_axis(dirs[0]) == (0, True)
    assert direction_to_axis(dirs[1]) == (2, False)
    assert direction_to_axis(dirs[2]) == (1, True)

    diag = normalize_directions([1.0, 1.0, 0.0], scaled_ndim=3)[0]
    assert direction_to_axis(diag) == (-1, False)


@pytest.mark.parametrize(
    "spec,ndim,expected_count",
    [
        ("all", 3, 6),
        ("axes", 3, 6),
        ("all-min", 3, 3),
        ("all-max", 3, 3),
        ("diagonals", 3, 8),
        ("diagonals:4", 3, 4),
        ("pairwise", 3, 12),
        ("pairwise-tradeoffs", 3, 6),
        ("simplex", 3, 4),
        ("random-sphere:7", 3, 7),
        ("sobol-sphere:8", 3, 8),
        ("halton-sphere:5", 3, 5),
        ("all-min+all-max", 3, 6),
        ("all+simplex", 3, 9),  # simplex vertex 0 is +e_0, deduplicated against 'all'
    ],
)
def test_builtin_direction_presets(spec, ndim, expected_count):
    rng = np.random.default_rng(123)
    dirs = resolve_directions(spec, scaled_ndim=ndim, rng=rng)
    assert dirs.shape == (expected_count, ndim)
    assert np.allclose(np.linalg.norm(dirs, axis=1), 1.0)


def test_simplex_geometry():
    d = 4
    verts = resolve_directions("simplex", scaled_ndim=d)
    assert verts.shape == (d + 1, d)
    gram = verts @ verts.T
    expected = np.full((d + 1, d + 1), -1.0 / d)
    np.fill_diagonal(expected, 1.0)
    assert np.allclose(gram, expected, atol=1e-6)


def test_custom_generator_registration_and_composition():
    def my_gen(scaled_ndim, *, rng=None, **kwargs):
        del rng, kwargs
        return np.ones((1, scaled_ndim), dtype=npfloat)

    register_direction_generator("test_all_ones", my_gen, overwrite=True)
    assert "test_all_ones" in list_direction_generators()
    assert get_direction_generator("test_all_ones") is my_gen

    dirs = resolve_directions(["all-max", "test_all_ones", [1.0, -1.0, 0.0]], scaled_ndim=3)
    assert dirs.shape == (5, 3)
    assert np.allclose(np.linalg.norm(dirs, axis=1), 1.0)


def test_population_arbitrary_direction_extremum_and_knee():
    """Verifies arbitrary diagonal direction maximizes d . s and finds its Pareto knee."""
    direction = np.array([1.0, 1.0], dtype=npfloat) / np.sqrt(2.0)
    pop = pp.Population(
        num_niches=2,
        pop_size=3,
        ndim=2,
        stable_sort=True,
        rng=np.random.default_rng(0),
        include_obj_in_fitness=False,
        niche_types=np.array([0, 1], dtype=npint),
        niche_directions=np.vstack([np.zeros(2, dtype=npfloat), direction]),
    )
    pop.maximize = False
    pop.lower_bounds[:] = 0.0
    pop.upper_bounds[:] = 10.0
    pop.update_hyperparameters(
        champ_count=1,
        elite_count=1,
        tourn_count=1,
        tourn_size=2,
        mutation_prob=np.array([0.1, 0.1], dtype=npfloat),
        mutation_sigma=np.array([0.1, 0.1], dtype=npfloat),
        mutation_alpha=0.0,
        crossover_prob=np.array([0.5, 0.5], dtype=npfloat),
        niche_elitism=True,
        noptimal_rel=0.2,
        noptimal_abs=0.0,
        violation_factor=10.0,
        mutation_scaler=np.ones(2, dtype=npfloat),
    )
    pop._load_optimum(np.empty([], dtype=npfloat), np.inf, 0.0, 0.0)

    # Optimum at (0, 0) obj=10 (thresh=12); diagonal extremum at (1, 1) obj=12; knee at (0.9, 0.9) obj=10.2
    pop.points[:] = np.array(
        [
            [[0.0, 0.0], [0.2, 0.2], [0.4, 0.4]],
            [[1.0, 1.0], [0.9, 0.9], [0.5, 0.5]],
        ],
        dtype=npfloat,
    )
    pop._scale_points()
    pop.raw_objectives[:] = np.array([[10.0, 10.1, 10.15], [12.0, 10.2, 10.18]], dtype=npfloat)
    pop.violations[:] = 0.0
    pop.penalized_objectives[:] = pop.raw_objectives
    pop.track_optima()

    assert np.allclose(pop.extrema_scaled_points[1], [1.0, 1.0])
    assert np.allclose(pop.optima_scaled_points[1], [0.9, 0.9])
    assert pop.niche_target_dims[1] == -1
    assert bool(pop.niche_is_min[1]) is False


def test_mhmga_arbitrary_directions_end_to_end_with_logger(tmp_path):
    """Runs MGAProblem with mixed arbitrary + preset directions and verifies logging."""
    prob = OptimizationProblem(
        objective=lambda x: np.sum((x - 0.5) ** 2, axis=1).astype(npfloat),
        bounds=(np.zeros(3, dtype=npfloat), np.ones(3, dtype=npfloat)),
        maximize=False,
        vectorized=True,
        constraints=False,
    )
    prefix = str(tmp_path / "dir_run")
    algo = MGAProblem(problem=prob, log_dir=prefix, log_freq=1, random_seed=42)
    custom_dirs = np.array([[1.0, 1.0, 0.0], [1.0, -1.0, 0.0]], dtype=npfloat)
    algo.add_niches(extrema_directions=["all-min", custom_dirs, "sobol-sphere:2"], diversity=1)

    # 1 opt + 3 all-min + 2 custom + 2 sobol + 1 diversity = 9 niches
    assert algo.num_niches == 9
    assert algo.niche_types.count(1) == 7

    # Re-adding scaled duplicate of [1, 1, 0] must be deduplicated
    algo.add_extrema_directions(np.array([[2.0, 2.0, 0.0]]))
    assert algo.num_niches == 9

    algo.update_hyperparameters(max_iter=4, pop_size=12, noptimal_rel=0.25)
    algo.step()
    res = algo.get_results()

    assert res["optima"].shape == (9, 3)
    meta_lines = (tmp_path / "dir_run-niche_metadata.csv").read_text().strip().splitlines()
    assert meta_lines[0] == "niche_id,niche_type,dim_k,is_min,direction"
    assert len(meta_lines) == 1 + 9
    assert (tmp_path / "dir_run-extrema.csv").exists()
    assert (tmp_path / "dir_run-pareto_fronts.csv").exists()
