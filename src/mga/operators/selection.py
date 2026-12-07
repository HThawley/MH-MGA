import numpy as np

from mga.commons.numba_overload import njit
from mga.commons.types import npintp, npfloat
import mga.commons.utils as utils


# =====================================================================
# Public Niche Selection API
# =====================================================================


@njit
def select_optimal(
    out_indices,
    objectives,
    scaled_points,
    local_offset,
    niche_size,
    maximize,
    champ_count,
    elite_count,
    tourn_count,
    tourn_size,
    rng,
    stable,
    deduplicate=True,
):
    """
    Selection for the optimum niche (Niche 0):
    champion + top elites (deduplicated across pool when deduplicate=True) + local tournament.
    """
    cost_key = -objectives if maximize else objectives

    if champ_count > 0:
        out_indices[:champ_count] = utils.argmin(cost_key)

    if elite_count > 0:
        if deduplicate:
            all_indices = np.arange(len(cost_key), dtype=npintp)
            order = _argsort(cost_key, stable)
            selected = np.empty(elite_count, dtype=npintp)
            count = _append_unique(selected, 0, order, all_indices, scaled_points, elite_count)
            _fill_remaining(selected, count, order, all_indices, elite_count)
        else:
            selected = _select_top_k(cost_key, elite_count, stable)
        out_indices[champ_count:champ_count + elite_count] = selected

    if tourn_count > 0:
        local_cost = cost_key[local_offset:local_offset + niche_size]
        _run_tournament(
            out_indices, champ_count + elite_count, tourn_count, tourn_size, local_cost, local_offset, rng
        )


@njit
def select_extreme(
    out_indices,
    dim_vals,
    nopt_mask,
    feas_mask,
    objectives,
    scaled_points,
    noptimal_threshold,
    local_offset,
    niche_size,
    maximize,
    maximize_secondary,
    champ_count,
    elite_count,
    tourn_count,
    tourn_size,
    rng,
    stable,
):
    """
    Pareto-first, extreme-ordered selection for extrema niches (type 1):
    - champ: strict extremum on dim_vals (tie-broken by objective), with directional fallback.
    - elites: deduplicated elites ranked by 2D Pareto front in (dim_vals, objectives),
      ordered most-extreme-first within each front, with directional fallback.
    - tournament: local tournament favouring Pareto-dominating then more extreme n-optimal
      individuals, with directional fallback.
    """
    total_pop = len(dim_vals)
    all_indices = np.arange(total_pop, dtype=npintp)
    x_key = -dim_vals if maximize_secondary else dim_vals
    c_key = -objectives if maximize else objectives
    thresh_key = npfloat(-noptimal_threshold if maximize else noptimal_threshold)

    if champ_count > 0:
        champ_idx = _get_best_extreme(all_indices, x_key, nopt_mask, c_key)
        if champ_idx == -1:
            fb_scores = _directional_fallback_scores(x_key, feas_mask, c_key, thresh_key)
            champ_idx = utils.argmin(fb_scores)
        out_indices[:champ_count] = champ_idx

    if elite_count > 0:
        nopt_indices = np.where(nopt_mask)[0]
        selected = np.empty(elite_count, dtype=npintp)
        selected_count = 0

        if len(nopt_indices) > 0:
            pareto_order = _pareto_extreme_order(x_key[nopt_indices], c_key[nopt_indices], stable)
            selected_count = _append_unique(selected, 0, pareto_order, nopt_indices, scaled_points, elite_count)

        if selected_count < elite_count:
            fb_scores = _directional_fallback_scores(x_key, feas_mask, c_key, thresh_key)
            fb_order = _argsort(fb_scores, stable)
            selected_count = _append_unique(selected, selected_count, fb_order, all_indices, scaled_points, elite_count)
            _fill_remaining(selected, selected_count, fb_order, all_indices, elite_count)

        out_indices[champ_count:champ_count + elite_count] = selected

    if tourn_count > 0:
        local_x = x_key[local_offset:local_offset + niche_size]
        local_nopt = nopt_mask[local_offset:local_offset + niche_size]
        local_feas = feas_mask[local_offset:local_offset + niche_size]
        local_c = c_key[local_offset:local_offset + niche_size]
        local_fb = _directional_fallback_scores(local_x, local_feas, local_c, thresh_key)

        draws = np.empty(tourn_size, dtype=npintp)
        start = champ_count + elite_count
        for m in range(tourn_count):
            for k in range(tourn_size):
                draws[k] = rng.integers(0, niche_size)
            winner = _get_best_extreme(draws, local_x, local_nopt, local_c)
            if winner == -1:
                winner = utils.argmin_with_indices(local_fb, draws)
            out_indices[start + m] = local_offset + winner


@njit
def select_diverse(
    out_indices,
    fitness,
    nopt_mask,
    objectives,
    maximize,
    champ_count,
    elite_count,
    tourn_count,
    tourn_size,
    rng,
    stable,
):
    """
    Local selection for diversity niches (type 2):
    ranks n-optimal points by highest fitness strictly ahead of non-n-optimal points ranked by objective.
    """
    cost_key = -objectives if maximize else objectives
    scores = _diversity_scores(fitness, nopt_mask, cost_key)

    if champ_count > 0:
        out_indices[:champ_count] = utils.argmin(scores)

    if elite_count > 0:
        out_indices[champ_count:champ_count + elite_count] = _select_top_k(scores, elite_count, stable)

    if tourn_count > 0:
        _run_tournament(out_indices, champ_count + elite_count, tourn_count, tourn_size, scores, 0, rng)


# =====================================================================
# Ranking & Scoring Helpers (All Lower-Is-Better)
# =====================================================================


@njit
def _diversity_scores(fitness, nopt_mask, cost_key):
    """Maps n-optimal points into [0, 1] by -fitness and non-n-optimal points into [10, 11] by cost_key."""
    n = len(fitness)
    scores = np.empty(n, dtype=npfloat)
    f_min, f_max = _masked_minmax(-fitness, nopt_mask, True)
    c_min, c_max = _masked_minmax(cost_key, nopt_mask, False)

    f_range = f_max - f_min
    c_range = c_max - c_min
    eps = npfloat(1e-12)

    for i in range(n):
        if nopt_mask[i]:
            scores[i] = (-fitness[i] - f_min) / (f_range + eps) if f_range > npfloat(0.0) else npfloat(0.0)
        elif np.isfinite(cost_key[i]):
            norm_c = (cost_key[i] - c_min) / (c_range + eps) if c_range > npfloat(0.0) else npfloat(0.0)
            scores[i] = npfloat(10.0) + norm_c
        else:
            scores[i] = npfloat(12.0)

    return scores


@njit
def _masked_minmax(values, mask, match_value):
    lo = npfloat(np.inf)
    hi = npfloat(-np.inf)
    for i in range(len(values)):
        if mask[i] == match_value and np.isfinite(values[i]):
            if values[i] < lo:
                lo = values[i]
            if values[i] > hi:
                hi = values[i]
    return lo, hi


@njit
def _get_best_extreme(indices, x_key, nopt_mask, c_key):
    """Returns the n-optimal index with lowest x_key, tie-broken by lowest c_key."""
    best_idx = -1
    best_x = npfloat(0.0)
    best_c = npfloat(0.0)

    for idx in indices:
        if not nopt_mask[idx]:
            continue
        x_val = x_key[idx]
        c_val = c_key[idx]
        if best_idx == -1 or x_val < best_x or (x_val == best_x and c_val < best_c):
            best_idx, best_x, best_c = idx, x_val, c_val

    return best_idx


@njit
def _pareto_extreme_order(x_key, c_key, stable):
    """Peels 2D non-dominated fronts in (x_key, c_key), ordered lowest-x_key first within each front."""
    n = len(x_key)
    remaining = _sort_primary_then_secondary(x_key, c_key, stable)
    rem_count = n
    ranked = np.empty(n, dtype=npintp)
    ranked_pos = 0
    next_rem = np.empty(n, dtype=npintp)

    while rem_count > 0:
        best_c = npfloat(np.inf)
        last_x = npfloat(np.inf)
        next_count = 0

        for pos in range(rem_count):
            idx = remaining[pos]
            c_val = c_key[idx]
            x_val = x_key[idx]
            if c_val < best_c or (x_val == last_x and c_val == best_c):
                ranked[ranked_pos] = idx
                ranked_pos += 1
                best_c = c_val
                last_x = x_val
            else:
                next_rem[next_count] = idx
                next_count += 1

        for k in range(next_count):
            remaining[k] = next_rem[k]
        rem_count = next_count

    return ranked


@njit
def _directional_fallback_scores(x_key, feas_mask, c_key, thresh_key):
    """Fallback score (lower is better) when n-optimal points are scarce: feasible in [0, 2), infeasible in [10, 12)."""
    n = len(x_key)
    scores = np.empty(n, dtype=npfloat)

    x_min, x_max = np.min(x_key), np.max(x_key)
    x_range = x_max - x_min

    excess = np.empty(n, dtype=npfloat)
    for i in range(n):
        diff = c_key[i] - thresh_key
        excess[i] = diff if diff > npfloat(0.0) else npfloat(0.0)

    e_min, e_max = np.min(excess), np.max(excess)
    e_range = e_max - e_min

    eps = npfloat(1e-12)
    half = npfloat(0.5)
    for i in range(n):
        x_norm = (x_key[i] - x_min) / (x_range + eps) if x_range > npfloat(0.0) else npfloat(0.0)
        e_norm = (excess[i] - e_min) / (e_range + eps) if e_range > npfloat(0.0) else npfloat(0.0)
        offset = npfloat(0.0) if feas_mask[i] else npfloat(10.0)
        scores[i] = offset + half * x_norm + half * e_norm

    return scores


# =====================================================================
# Shared Selection & Deduplication Primitives
# =====================================================================


@njit
def _stabilize_sort(indices, values):
    """Sorts equal-value blocks by index for deterministic tie-breaking."""
    i = 1
    while i < len(indices):
        if values[indices[i]] == values[indices[i - 1]]:
            start = i - 1
            while i < len(indices) and values[indices[i]] == values[indices[start]]:
                i += 1
            indices[start:i].sort()
        else:
            i += 1


@njit
def _argsort(values, stable):
    order = np.argsort(values)
    if stable:
        _stabilize_sort(order, values)
    return order


@njit
def _sort_primary_then_secondary(primary_key, secondary_key, stable):
    """Sorts indices ascending by primary_key, breaking ties ascending by secondary_key."""
    order = _argsort(primary_key, stable)
    n = len(order)
    i = 0
    while i < n:
        j = i + 1
        while j < n and primary_key[order[j]] == primary_key[order[i]]:
            j += 1
        if j - i > 1:
            block = order[i:j].copy()
            sec_order = _argsort(secondary_key[block], stable)
            for k in range(j - i):
                order[i + k] = block[sec_order[k]]
        i = j
    return order


@njit
def _select_top_k(values, k, stable):
    """Returns indices of the k smallest entries in values."""
    if k == len(values):
        return np.arange(k, dtype=npintp)
    if stable:
        return _argsort(values, True)[:k]
    return np.argpartition(values, k)[:k]


@njit
def _run_tournament(out_indices, start, count, tourn_size, local_scores, local_offset, rng):
    """Runs count local tournaments minimizing local_scores."""
    niche_size = len(local_scores)
    draws = np.empty(tourn_size, dtype=npintp)
    for m in range(count):
        for k in range(tourn_size):
            draws[k] = rng.integers(0, niche_size)
        out_indices[start + m] = local_offset + utils.argmin_with_indices(local_scores, draws)


@njit(inline="always")
def is_duplicate_point(p1, p2, rtol=1e-5, atol=1e-6):
    """Fast early-exit check for whether two 1D points are near-clones."""
    for k in range(p1.shape[0]):
        diff = abs(p1[k] - p2[k])
        scale = max(abs(p1[k]), abs(p2[k]))
        if diff > atol + rtol * scale:
            return False
    return True


@njit
def _append_unique(out, selected_count, sorted_order, pool_indices, scaled_points, target_n):
    """Appends non-duplicate indices from sorted_order into out up to target_n."""
    for pos in range(len(sorted_order)):
        if selected_count == target_n:
            break
        cand_idx = pool_indices[sorted_order[pos]]
        cand_pt = scaled_points[cand_idx]

        is_dup = False
        for s in range(selected_count):
            if is_duplicate_point(cand_pt, scaled_points[out[s]]):
                is_dup = True
                break

        if not is_dup:
            out[selected_count] = cand_idx
            selected_count += 1
    return selected_count


@njit
def _fill_remaining(out, selected_count, sorted_order, pool_indices, target_n):
    """Wraps around selected (or ordered) indices if fewer than target_n unique points exist."""
    if selected_count >= target_n:
        return
    fallback_len = selected_count if selected_count > 0 else len(sorted_order)
    for rem in range(selected_count, target_n):
        if selected_count > 0:
            out[rem] = out[rem % fallback_len]
        else:
            out[rem] = pool_indices[sorted_order[rem % fallback_len]]
