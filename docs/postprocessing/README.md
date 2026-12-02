# `src/mga/postprocessing/` — Layer 2: Space Projection & Alternative Selection

## Summary
The `mga.postprocessing` subpackage provides standalone utilities for projecting candidate solutions into a scaled evaluation space and selecting a compact, topologically diverse subset of near-optimal alternatives after an optimisation run.

---

## Module Breakdown

### 1. [`selection.py`](../../src/mga/postprocessing/selection.py)
- **`project_space(points, space_scaler=None)`**: Projects an `(N, ndim)` decision matrix using either an element-wise 1D scaling vector or a 2D linear projection matrix (`points @ space_scaler`), matching `Population._scale_points()`.
- **`get_diverse_indices(points, n, strategy="max-min", fitness_method="l2")`**: Greedily selects `n` diverse row indices, always anchoring at index `0` (assumed to be the global optimum):
  - **`strategy="max-min"`**: Iteratively picks the unselected candidate maximizing its minimum distance to all already-selected points under `"l1"`, `"l2"`, or `"angular"` separation (bootstrapping the first angular step with squared L2 distance from the anchor).
  - **`strategy="vesa"`**: Iteratively picks the candidate yielding the largest marginal increase in the Volume Estimation by Shadow Addition (VESA) metric.
