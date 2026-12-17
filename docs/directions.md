# `src/mga/directions.py` — Directional Extrema & Generator Registry

## Summary
`directions.py` provides the mathematical and extensible foundation for directional extrema search in scaled space $\mathbb{R}^{d_s}$. Every extremum niche maximizes a linear functional $p_i(\mathbf{s}) = \mathbf{d}_i \cdot \mathbf{s}$ along a unit direction vector $\mathbf{d}_i \in S^{d_s - 1}$ (absorbing minimization into the sign of $\mathbf{d}_i$). Axis-aligned extrema ($\pm \mathbf{e}_k$) are exact special cases of this representation.

---

## Core Utilities

- **`normalize_directions(directions, scaled_ndim, *, tol=1e-12) -> np.ndarray`**: Validates finite 1D/2D numeric arrays, rejects zero-norm vectors, and returns a contiguous `(K, scaled_ndim)` unit-vector array.
- **`deduplicate_directions(new_directions, existing_directions=None, *, cos_tol=1e-6) -> np.ndarray`**: Order-preserving cosine-similarity deduplication ($\mathbf{d}_a \cdot \mathbf{d}_b \ge 1 - \text{cos\_tol}$).
- **`axes_to_directions(target_dims, is_min, scaled_ndim) -> np.ndarray`**: Converts legacy `(target_dims, is_min)` arrays into signed standard basis vectors (`-e_k` when `is_min=True`, `+e_k` otherwise), clamping invalid indices.
- **`direction_to_axis(direction, *, tol=1e-9) -> tuple[int, bool]`**: Detects whether a direction vector is a signed standard basis vector (`(k, is_min)`) or a general direction (`(-1, False)`), enabling backwards-compatible properties and logging.

---

## Generator Registry & Built-In Presets

Custom direction generators follow the `DirectionGenerator` signature `fn(scaled_ndim: int, *, rng: np.random.Generator | None = None, **kwargs) -> np.ndarray` and can be registered dynamically via:
- **`register_direction_generator(name, generator, *, aliases=(), overwrite=False)`**
- **`get_direction_generator(name)`**
- **`list_direction_generators()`**

| Preset Name | Aliases | Directions Generated |
| :--- | :--- | :--- |
| `"all"` | `"axes"` | All $2d_s$ signed coordinate axes (`[-e0, +e0, -e1, +e1, ...]`). |
| `"all-min"` | `"axes-min"` | All $d_s$ negative coordinate axes ($-I_{d_s}$). |
| `"all-max"` | `"axes-max"` | All $d_s$ positive coordinate axes ($+I_{d_s}$). |
| `"diagonals"` | `"corners"` | Normalized $\pm 1 / \sqrt{d_s}$ hypercube corners (supports `:N` count; required when $d_s > 10$). |
| `"pairwise"` | — | Normalized $\frac{1}{\sqrt{2}}(\pm \mathbf{e}_i \pm \mathbf{e}_j)$ for all $i < j$. |
| `"pairwise-tradeoffs"` | — | Normalized opposite-sign pairs $\frac{1}{\sqrt{2}}(+\mathbf{e}_i - \mathbf{e}_j)$ and $\frac{1}{\sqrt{2}}(-\mathbf{e}_i + \mathbf{e}_j)$. |
| `"simplex"` | — | $d_s + 1$ regular simplex vertices centered at the origin (equal pairwise angle $\arccos(-1/d_s)$). |
| `"random-sphere"` | `"hypersphere"` | `n` isotropic random unit vectors on $S^{d_s - 1}$ (default `n = 2 * scaled_ndim`). |
| `"sobol-sphere"` | `"quasi-sphere"` | `n` low-discrepancy Sobol quasi-random unit vectors on $S^{d_s - 1}$. |
| `"halton-sphere"` | — | `n` low-discrepancy Halton quasi-random unit vectors on $S^{d_s - 1}$. |

---

## Specification Resolver (`resolve_directions`)
`resolve_directions(spec, scaled_ndim, *, rng=None, deduplicate=True, cos_tol=1e-6, **kwargs)` accepts:
- `None` or `"none"` → empty `(0, scaled_ndim)` array.
- `str` → registered preset name, optional `:N` count suffix (e.g. `"sobol-sphere:16"`), and `+`-separated composition (e.g. `"all+simplex"`, `"all-min+sobol-sphere:12"`).
- `Callable` → custom `DirectionGenerator` callable.
- 1D or 2D numeric array-like → explicit direction vector(s).
- `Sequence` of any combination of the above → resolved, stacked, and cosine-deduplicated.
