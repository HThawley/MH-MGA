from __future__ import annotations

from collections.abc import Callable, Sequence
import itertools
from typing import Any

import numpy as np
from scipy.stats import norm, qmc

from mga.commons.types import npfloat, npint

DirectionGenerator = Callable[..., np.ndarray]

_DIRECTION_REGISTRY: dict[str, DirectionGenerator] = {}


def register_direction_generator(
    name: str,
    generator: DirectionGenerator,
    *,
    aliases: Sequence[str] = (),
    overwrite: bool = False,
) -> None:
    """Registers a named direction generator callable in the global registry."""
    if not callable(generator):
        raise TypeError(f"Direction generator for '{name}' must be callable.")

    keys = [name.strip().lower(), *(a.strip().lower() for a in aliases)]
    for key in keys:
        if not key:
            raise ValueError("Direction generator name must be a non-empty string.")
        if key in _DIRECTION_REGISTRY and not overwrite:
            raise ValueError(f"Direction generator '{key}' is already registered.")
        _DIRECTION_REGISTRY[key] = generator


def get_direction_generator(name: str) -> DirectionGenerator:
    """Retrieves a registered direction generator by name (case-insensitive)."""
    key = name.strip().lower()
    if key not in _DIRECTION_REGISTRY:
        available = ", ".join(sorted(_DIRECTION_REGISTRY.keys()))
        raise ValueError(f"Unknown direction generator '{name}'. Available: {available}")
    return _DIRECTION_REGISTRY[key]


def list_direction_generators() -> list[str]:
    """Returns sorted names of all registered direction generators."""
    return sorted(_DIRECTION_REGISTRY.keys())


def normalize_directions(
    directions: np.ndarray | Sequence[Any],
    scaled_ndim: int,
    *,
    tol: float = 1e-12,
) -> np.ndarray:
    """Validates and unit-normalizes direction vectors to shape (K, scaled_ndim)."""
    if scaled_ndim < 1:
        raise ValueError(f"'scaled_ndim' must be >= 1. Got: {scaled_ndim}")

    arr = np.asarray(directions, dtype=npfloat)
    if arr.size == 0:
        return np.empty((0, scaled_ndim), dtype=npfloat)

    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    elif arr.ndim != 2:
        raise ValueError(f"'directions' must be a 1D or 2D array. Got {arr.ndim}D array.")

    if arr.shape[1] != scaled_ndim:
        raise ValueError(
            f"Direction vectors must have length scaled_ndim={scaled_ndim}. Got shape {arr.shape}."
        )

    if not np.all(np.isfinite(arr)):
        raise ValueError("Direction vectors must contain only finite numeric values.")

    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if np.any(norms <= tol):
        raise ValueError("Direction vectors must be non-zero.")

    return np.ascontiguousarray(arr / norms, dtype=npfloat)


def deduplicate_directions(
    new_directions: np.ndarray,
    existing_directions: np.ndarray | None = None,
    *,
    cos_tol: float = 1e-6,
) -> np.ndarray:
    """
    Filters out duplicate unit direction vectors using cosine similarity while preserving order.
    Two unit vectors are considered duplicates if dot(d_a, d_b) >= 1 - cos_tol.
    """
    if new_directions.size == 0:
        return np.empty((0, new_directions.shape[1]), dtype=npfloat)

    threshold = npfloat(1.0 - cos_tol)
    kept: list[np.ndarray] = []
    if existing_directions is not None and existing_directions.size > 0:
        for row in existing_directions:
            if np.linalg.norm(row) > 1e-12:
                kept.append(row)

    novel: list[np.ndarray] = []
    for vec in new_directions:
        is_dup = False
        for ref in kept:
            if float(np.dot(vec, ref)) >= threshold:
                is_dup = True
                break
        if not is_dup:
            kept.append(vec)
            novel.append(vec)

    if not novel:
        return np.empty((0, new_directions.shape[1]), dtype=npfloat)
    return np.ascontiguousarray(np.vstack(novel), dtype=npfloat)


def axes_to_directions(
    target_dims: np.ndarray | Sequence[int],
    is_min: np.ndarray | Sequence[bool],
    scaled_ndim: int,
) -> np.ndarray:
    """Converts legacy (target_dims, is_min) arrays into signed standard basis vectors."""
    dims_arr = np.asarray(target_dims, dtype=npint)
    min_arr = np.asarray(is_min, dtype=np.bool_)

    if dims_arr.ndim != 1 or min_arr.ndim != 1:
        raise ValueError("'target_dims' and 'is_min' must be 1D arrays.")
    if len(dims_arr) != len(min_arr):
        raise ValueError("Length of 'target_dims' and 'is_min' must match.")

    valid_mask = (dims_arr >= 0) & (dims_arr < scaled_ndim)
    dims_arr = dims_arr[valid_mask]
    min_arr = min_arr[valid_mask]

    if len(dims_arr) == 0:
        return np.empty((0, scaled_ndim), dtype=npfloat)

    dirs = np.zeros((len(dims_arr), scaled_ndim), dtype=npfloat)
    for row_idx, (dim_k, minimize) in enumerate(zip(dims_arr, min_arr)):
        dirs[row_idx, int(dim_k)] = npfloat(-1.0 if minimize else 1.0)
    return dirs


def direction_to_axis(direction: np.ndarray, *, tol: float = 1e-9) -> tuple[int, bool]:
    """
    If `direction` is a signed standard basis vector (+/- e_k within `tol`),
    returns `(k, is_min)`. Otherwise returns `(-1, False)`.
    """
    if direction.size == 0:
        return -1, False
    norm_val = float(np.linalg.norm(direction))
    if norm_val <= tol:
        return -1, False

    unit = direction / norm_val
    abs_u = np.abs(unit)
    k = int(np.argmax(abs_u))
    if abs(float(abs_u[k]) - 1.0) > tol:
        return -1, False

    # Check all other components are effectively zero
    mask = np.ones(unit.shape[0], dtype=np.bool_)
    mask[k] = False
    if np.any(abs_u[mask] > tol):
        return -1, False

    return k, bool(unit[k] < 0.0)


# =====================================================================
# Built-in Direction Generators
# =====================================================================


def generate_axes_all(scaled_ndim: int, *, rng: np.random.Generator | None = None, **kwargs) -> np.ndarray:
    """Generates all 2*d signed coordinate axis directions: [-e0, +e0, -e1, +e1, ...]."""
    del rng, kwargs
    dims = np.repeat(np.arange(scaled_ndim, dtype=npint), 2)
    is_min = np.tile(np.array([True, False], dtype=np.bool_), scaled_ndim)
    return axes_to_directions(dims, is_min, scaled_ndim)


def generate_axes_min(scaled_ndim: int, *, rng: np.random.Generator | None = None, **kwargs) -> np.ndarray:
    """Generates all d minimizing coordinate axis directions: -I_d."""
    del rng, kwargs
    return -np.eye(scaled_ndim, dtype=npfloat)


def generate_axes_max(scaled_ndim: int, *, rng: np.random.Generator | None = None, **kwargs) -> np.ndarray:
    """Generates all d maximizing coordinate axis directions: +I_d."""
    del rng, kwargs
    return np.eye(scaled_ndim, dtype=npfloat)


def generate_diagonals(
    scaled_ndim: int,
    *,
    rng: np.random.Generator | None = None,
    n: int | None = None,
    **kwargs,
) -> np.ndarray:
    """Generates normalized hypercube corner (+/- 1) directions."""
    del kwargs
    total = 1 << scaled_ndim
    if n is None:
        if scaled_ndim > 10:
            raise ValueError(
                f"Full 'diagonals' for scaled_ndim={scaled_ndim} would generate {total} directions. "
                "Specify a count, e.g. 'diagonals:32'."
            )
        corners = np.array(list(itertools.product((-1.0, 1.0), repeat=scaled_ndim)), dtype=npfloat)
        return normalize_directions(corners, scaled_ndim)

    if n < 1:
        raise ValueError(f"Direction count 'n' must be >= 1. Got: {n}")

    if n >= total and scaled_ndim <= 10:
        corners = np.array(list(itertools.product((-1.0, 1.0), repeat=scaled_ndim)), dtype=npfloat)
        return normalize_directions(corners, scaled_ndim)

    gen = rng if rng is not None else np.random.default_rng()
    target = min(int(n), total)
    seen: set[tuple[int, ...]] = set()
    rows: list[np.ndarray] = []
    max_attempts = max(100, target * 20)
    attempts = 0
    while len(rows) < target and attempts < max_attempts:
        signs = gen.choice(np.array([-1.0, 1.0], dtype=npfloat), size=scaled_ndim)
        key = tuple(int(s) for s in signs)
        if key not in seen:
            seen.add(key)
            rows.append(signs)
        attempts += 1
    return normalize_directions(np.vstack(rows), scaled_ndim)


def generate_pairwise(
    scaled_ndim: int,
    *,
    rng: np.random.Generator | None = None,
    tradeoffs_only: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Generates normalized pairwise +/- e_i +/- e_j directions for all i < j.
    If `tradeoffs_only=True`, only opposite-sign pairs (+e_i - e_j, -e_i + e_j) are generated.
    """
    del rng, kwargs
    if scaled_ndim < 2:
        return np.empty((0, scaled_ndim), dtype=npfloat)

    sign_pairs = ((1.0, -1.0), (-1.0, 1.0)) if tradeoffs_only else (
        (-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)
    )
    rows: list[np.ndarray] = []
    for i in range(scaled_ndim):
        for j in range(i + 1, scaled_ndim):
            for si, sj in sign_pairs:
                vec = np.zeros(scaled_ndim, dtype=npfloat)
                vec[i] = si
                vec[j] = sj
                rows.append(vec)
    return normalize_directions(np.vstack(rows), scaled_ndim)


def generate_pairwise_tradeoffs(
    scaled_ndim: int,
    *,
    rng: np.random.Generator | None = None,
    **kwargs,
) -> np.ndarray:
    """Generates normalized opposite-sign pairwise tradeoff directions (+e_i - e_j and -e_i + e_j)."""
    return generate_pairwise(scaled_ndim, rng=rng, tradeoffs_only=True, **kwargs)


def generate_simplex(scaled_ndim: int, *, rng: np.random.Generator | None = None, **kwargs) -> np.ndarray:
    """
    Generates d + 1 unit direction vectors forming a regular simplex centered at the origin in R^d
    (minimal positively spanning set with equal pairwise angles arccos(-1/d)).
    """
    del rng, kwargs
    d = scaled_ndim
    if d == 1:
        return np.array([[-1.0], [1.0]], dtype=npfloat)

    # Standard recursive construction of regular simplex vertices in R^d
    verts = np.zeros((d + 1, d), dtype=npfloat)
    for k in range(d):
        # Set k-th coordinate for vertex k and remaining vertices
        r2 = max(0.0, 1.0 - float(np.sum(verts[k, :k] ** 2)))
        val = np.sqrt(r2)
        verts[k, k] = val
        if k < d:
            rem = d - k
            verts[k + 1 :, k] = -val / rem
    return normalize_directions(verts, d)


def generate_random_sphere(
    scaled_ndim: int,
    *,
    rng: np.random.Generator | None = None,
    n: int | None = None,
    **kwargs,
) -> np.ndarray:
    """Generates `n` isotropic random unit directions on S^{d-1} via Gaussian normalization."""
    del kwargs
    count = 2 * scaled_ndim if n is None else int(n)
    if count < 1:
        raise ValueError(f"Direction count 'n' must be >= 1. Got: {count}")

    gen = rng if rng is not None else np.random.default_rng()
    raw = gen.standard_normal((count, scaled_ndim))
    norms = np.linalg.norm(raw, axis=1)
    bad = norms <= 1e-12
    while np.any(bad):
        raw[bad] = gen.standard_normal((int(np.sum(bad)), scaled_ndim))
        norms = np.linalg.norm(raw, axis=1)
        bad = norms <= 1e-12
    return normalize_directions(raw, scaled_ndim)


def _qmc_sphere(
    sampler_cls: type,
    scaled_ndim: int,
    *,
    rng: np.random.Generator | None = None,
    n: int | None = None,
) -> np.ndarray:
    count = 2 * scaled_ndim if n is None else int(n)
    if count < 1:
        raise ValueError(f"Direction count 'n' must be >= 1. Got: {count}")

    if scaled_ndim == 1:
        return generate_axes_all(1)[: min(count, 2)]

    sampler = sampler_cls(d=scaled_ndim, scramble=True, seed=rng)
    u = sampler.random(n=count)
    u = np.clip(u, 1e-6, 1.0 - 1e-6)
    gaussian = norm.ppf(u)
    norms = np.linalg.norm(gaussian, axis=1)
    bad = norms <= 1e-12
    if np.any(bad):
        fallback_rng = rng if rng is not None else np.random.default_rng()
        gaussian[bad] = fallback_rng.standard_normal((int(np.sum(bad)), scaled_ndim))
    return normalize_directions(gaussian, scaled_ndim)


def generate_sobol_sphere(
    scaled_ndim: int,
    *,
    rng: np.random.Generator | None = None,
    n: int | None = None,
    **kwargs,
) -> np.ndarray:
    """Generates `n` low-discrepancy Sobol unit directions on S^{d-1}."""
    del kwargs
    return _qmc_sphere(qmc.Sobol, scaled_ndim, rng=rng, n=n)


def generate_halton_sphere(
    scaled_ndim: int,
    *,
    rng: np.random.Generator | None = None,
    n: int | None = None,
    **kwargs,
) -> np.ndarray:
    """Generates `n` low-discrepancy Halton unit directions on S^{d-1}."""
    del kwargs
    return _qmc_sphere(qmc.Halton, scaled_ndim, rng=rng, n=n)


# Register all built-in generators
register_direction_generator("all", generate_axes_all, aliases=("axes",))
register_direction_generator("all-min", generate_axes_min, aliases=("axes-min",))
register_direction_generator("all-max", generate_axes_max, aliases=("axes-max",))
register_direction_generator("diagonals", generate_diagonals, aliases=("corners",))
register_direction_generator("pairwise", generate_pairwise)
register_direction_generator("pairwise-tradeoffs", generate_pairwise_tradeoffs)
register_direction_generator("simplex", generate_simplex)
register_direction_generator("random-sphere", generate_random_sphere, aliases=("hypersphere",))
register_direction_generator("sobol-sphere", generate_sobol_sphere, aliases=("quasi-sphere",))
register_direction_generator("halton-sphere", generate_halton_sphere)


# =====================================================================
# Specification Resolver
# =====================================================================


def _resolve_string_spec(
    spec: str,
    scaled_ndim: int,
    *,
    rng: np.random.Generator | None = None,
    **kwargs,
) -> np.ndarray:
    cleaned = spec.strip()
    if not cleaned or cleaned.lower() == "none":
        return np.empty((0, scaled_ndim), dtype=npfloat)

    parts = [p.strip() for p in cleaned.split("+") if p.strip()]
    chunks: list[np.ndarray] = []
    for part in parts:
        part_kwargs = dict(kwargs)
        if ":" in part:
            name, count_str = part.split(":", 1)
            try:
                part_kwargs["n"] = int(count_str.strip())
            except ValueError as exc:
                raise ValueError(
                    f"Invalid direction count in specification '{part}'. Expected integer after ':'."
                ) from exc
        else:
            name = part

        gen_fn = get_direction_generator(name)
        chunk = gen_fn(scaled_ndim, rng=rng, **part_kwargs)
        chunks.append(normalize_directions(chunk, scaled_ndim))

    if not chunks:
        return np.empty((0, scaled_ndim), dtype=npfloat)
    return np.ascontiguousarray(np.vstack(chunks), dtype=npfloat)


def _is_numeric_sequence(obj: Any) -> bool:
    if isinstance(obj, np.ndarray):
        return np.issubdtype(obj.dtype, np.number)
    if isinstance(obj, (list, tuple)):
        if len(obj) == 0:
            return True
        first = obj[0]
        if isinstance(first, (int, float, np.number)) and not isinstance(first, bool):
            return True
        if isinstance(first, (list, tuple, np.ndarray)):
            return all(_is_numeric_sequence(el) for el in obj)
    return False


def resolve_directions(
    spec: str | np.ndarray | DirectionGenerator | Sequence[Any] | None,
    scaled_ndim: int,
    *,
    rng: np.random.Generator | None = None,
    deduplicate: bool = True,
    cos_tol: float = 1e-6,
    **kwargs,
) -> np.ndarray:
    """
    Resolves a direction specification into a unit-normalized (K, scaled_ndim) array.

    Supported specs:
    - `None` or `"none"`: empty (0, scaled_ndim) array.
    - `str`: registered generator name (e.g. `"all"`, `"simplex"`, `"sobol-sphere:16"`),
      optionally composed with `+` (e.g. `"all+sobol-sphere:10"`).
    - `Callable`: generator function `fn(scaled_ndim, rng=rng, **kwargs) -> np.ndarray`.
    - 1D or 2D numeric array-like: explicit direction vector(s).
    - `Sequence` of any of the above: resolved and concatenated.
    """
    if spec is None:
        return np.empty((0, scaled_ndim), dtype=npfloat)

    if isinstance(spec, str):
        resolved = _resolve_string_spec(spec, scaled_ndim, rng=rng, **kwargs)
    elif callable(spec):
        resolved = normalize_directions(spec(scaled_ndim, rng=rng, **kwargs), scaled_ndim)
    elif _is_numeric_sequence(spec):
        resolved = normalize_directions(spec, scaled_ndim)
    elif isinstance(spec, (list, tuple)):
        chunks = [
            resolve_directions(item, scaled_ndim, rng=rng, deduplicate=False, cos_tol=cos_tol, **kwargs)
            for item in spec
        ]
        non_empty = [c for c in chunks if c.size > 0]
        resolved = np.ascontiguousarray(np.vstack(non_empty), dtype=npfloat) if non_empty else np.empty(
            (0, scaled_ndim), dtype=npfloat
        )
    else:
        raise TypeError(
            f"Unsupported direction specification of type '{type(spec).__name__}'. "
            "Expected str, array-like, callable, or sequence of specifications."
        )

    if deduplicate and resolved.size > 0:
        resolved = deduplicate_directions(resolved, cos_tol=cos_tol)
    return resolved
