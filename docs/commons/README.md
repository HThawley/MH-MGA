# `src/mga/commons/` — Layer 0: Shared Constants, Types, JIT Overloads & Helpers

## Summary
The `mga.commons` subpackage is the foundational layer of the library with zero dependencies on other `mga` subpackages. It centralizes environment-driven runtime configuration, precision-aware scalar/array types, Numba `@njit` fallbacks for pure-Python debugging, and low-level Numba-compatible reduction utilities.

---

## Module Breakdown

### 1. [`constants.py`](../../src/mga/commons/constants.py)
Reads environment variables **at import time** (must be set before importing any `mga` module):
- **`JIT_ENABLED`**: Controlled by `MGA_JIT_ENABLED` (default `False`). Enables or disables Numba JIT compilation across the library.
- **`USE_32BIT`**: Controlled by `MGA_USE_32BIT` (default `False`). Switches floating-point and integer storage between 64-bit (`float64`/`int64`) and 32-bit (`float32`/`int32`).

### 2. [`numba_overload.py`](../../src/mga/commons/numba_overload.py)
Re-exports `njit`, `prange`, `jitclass`, and Numba scalar types (`int32`, `int64`, `float32`, `float64`, `boolean`) when `JIT_ENABLED=True`, or provides transparent no-op decorators, `range` fallback for `prange`, and NumPy-backed mock types when `JIT_ENABLED=False` so the full algorithm can be debugged in standard Python.

### 3. [`types.py`](../../src/mga/commons/types.py)
Defines precision-aware type aliases switched by `USE_32BIT`:
- NumPy dtypes: `npint` (`int32`/`int64`), `npintp` (`int64`), `npfloat` (`float32`/`float64`).
- Numba dtypes: `nbint`, `nbintp`, `nbfloat`, `boolean`.

### 4. [`utils.py`](../../src/mga/commons/utils.py)
`@njit`-compiled numerical primitives used by operators and metrics:
- 1D/2D `argmax` / `argmin` / `argm` variants with optional boolean masks and index subsets.
- `uniform_dither` / `loguniform_dither` helpers.
- `safe_divide_scalar` / `safe_divide_array` zero-safe division utilities.
