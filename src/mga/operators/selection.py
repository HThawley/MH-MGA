import numpy as np

from mga.commons.numba_overload import njit
from mga.commons.types import npintp, npfloat
import mga.commons.utils as utils


# =====================================================================
# Local Niche Selection API
# =====================================================================


@njit
def selection(
    out_indices,
    selection_criterion,
    maximize,
    champ_count,
    elite_count,
    tourn_count,
    tourn_size,
    niche_size,
    rng,
    stable,
):
    """Selects individuals locally within a niche using elitism and tournament selection."""
    if champ_count > 0:
        _select_champ(out_indices, selection_criterion, champ_count, 0, maximize)
    if elite_count > 0:
        _select_elite(out_indices, selection_criterion, elite_count, champ_count, maximize, stable)
    if tourn_count > 0:
        _select_tournament(
            out_indices, selection_criterion, tourn_count, tourn_size,
            champ_count + elite_count, niche_size, rng, maximize,
        )


@njit
def selection_with_fallback(
    out_indices,
    fitness,
    noptimal_mask,
    penalized_objectives,
    maximize,
    maximize_secondary,
    epsilon_rel,
    epsilon_abs,
    champ_count,
    elite_count,
    tourn_count,
    tourn_size,
    niche_size,
    rng,
    stable,
):
    """Local selection on secondary criterion, falling back to penalized_objectives if needed."""
    if champ_count > 0:
        _select_champ_with_fallback(
            out_indices, fitness, noptimal_mask, penalized_objectives,
            champ_count, 0, maximize, maximize_secondary, epsilon_rel, epsilon_abs,
        )
    if elite_count > 0:
        _select_elite_with_fallback(
            out_indices, fitness, noptimal_mask, penalized_objectives,
            elite_count, champ_count, maximize, maximize_secondary, epsilon_rel, epsilon_abs, stable,
        )
    if tourn_count > 0:
        _select_tournament_with_fallback(
            out_indices, fitness, noptimal_mask, penalized_objectives,
            tourn_count, tourn_size, champ_count + elite_count, niche_size,
            rng, maximize, maximize_secondary, epsilon_rel, epsilon_abs,
        )


# =====================================================================
# Global Selection API (Cost Optimum Niche 0 & Extrema Niches)
# =====================================================================


@njit
def selection_global_cost(
    out_flat_indices,
    flat_penalized_objectives,
    flat_scaled_points,
    local_offset,
    niche_size,
    maximize,
    champ_count,
    elite_count,
    tourn_count,
    tourn_size,
    rng,
    stable,
):
    """
    Global cost selection for Niche 0:
    global champion + global deduplicated elites + local tournament.
    """
    if champ_count > 0:
        _select_champ(out_flat_indices, flat_penalized_objectives, champ_count, 0, maximize)

    if elite_count > 0:
        all_indices = np.arange(len(flat_penalized_objectives), dtype=npintp)
        key = -flat_penalized_objectives if maximize else flat_penalized_objectives
        sorted_order = _argsort_maybe_stable(key, stable)
        selected = np.empty(elite_count, dtype=npintp)
        count = _append_unique(selected, 0, sorted_order, all_indices, flat_scaled_points, elite_count)
        _fill_remaining(selected, count, sorted_order, all_indices, elite_count)
        _assign_multiple_indices(out_flat_indices, selected, elite_count, champ_count)

    if tourn_count > 0:
        local_tourn = np.empty(tourn_count, dtype=npintp)
        local_criterion = flat_penalized_objectives[local_offset:local_offset + niche_size]
        _select_tournament(local_tourn, local_criterion, tourn_count, tourn_size, 0, niche_size, rng, maximize)
        start = champ_count + elite_count
        for m in range(tourn_count):
            out_flat_indices[start + m] = local_offset + local_tourn[m]


@njit
def selection_global_extrema(
    out_flat_indices,
    flat_dim_vals,
    flat_noptimal_mask,
    flat_feasible_mask,
    flat_penalized_objectives,
    flat_scaled_points,
    noptimal_threshold,
    local_offset,
    niche_size,
    maximize,
    maximize_secondary,
    epsilon_rel,
    epsilon_abs,
    champ_count,
    elite_count,
    tourn_count,
    tourn_size,
    rng,
    stable,
):
    """
    Global Pareto-first, extreme-ordered selection for extrema niches:
    - champ: strict global extremum on dim_k (tie-broken by objective), with directional fallback.
    - elites: global deduplicated elites ranked by 2D Pareto front in (dim_k, objective),
      ordered most-extreme-first within each front, with directional fallback.
    - tournament: local tournament favouring Pareto-dominating then more extreme n-optimal
      individuals, with directional fallback.
    """
    total_pop = len(flat_dim_vals)
    all_indices = np.arange(total_pop, dtype=npintp)

    # 1. Global Champion (strict extremum, tie-broken by objective)
    if champ_count > 0:
        champ_idx = _get_best_extreme(
            all_indices, flat_dim_vals, flat_noptimal_mask,
            flat_penalized_objectives, maximize, maximize_secondary,
        )
        if champ_idx == -1:
            fb_scores = _calculate_directional_fallback_scores(
                flat_dim_vals, flat_feasible_mask, flat_penalized_objectives,
                noptimal_threshold, maximize, maximize_secondary,
            )
            champ_idx = utils.argm(fb_scores, False)
        _assign_single_index(out_flat_indices, champ_idx, champ_count, 0)

    # 2. Global Deduplicated Elites (Pareto-first, extreme-ordered)
    if elite_count > 0:
        nopt_indices = np.where(flat_noptimal_mask)[0]
        selected = np.empty(elite_count, dtype=npintp)
        selected_count = 0

        if len(nopt_indices) > 0:
            pareto_order = _pareto_extreme_order(
                flat_dim_vals[nopt_indices],
                flat_penalized_objectives[nopt_indices],
                maximize,
                maximize_secondary,
                stable,
            )
            selected_count = _append_unique(
                selected, 0, pareto_order, nopt_indices, flat_scaled_points, elite_count
            )

        if selected_count < elite_count:
            fb_scores = _calculate_directional_fallback_scores(
                flat_dim_vals, flat_feasible_mask, flat_penalized_objectives,
                noptimal_threshold, maximize, maximize_secondary,
            )
            fb_order = _argsort_maybe_stable(fb_scores, stable)
            selected_count = _append_unique(
                selected, selected_count, fb_order, all_indices, flat_scaled_points, elite_count
            )
            _fill_remaining(selected, selected_count, fb_order, all_indices, elite_count)

        _assign_multiple_indices(out_flat_indices, selected, elite_count, champ_count)

    # 3. Local Tournament (Pareto-dominance + extreme bias, with directional fallback)
    if tourn_count > 0:
        local_vals = flat_dim_vals[local_offset:local_offset + niche_size]
        local_nopt = flat_noptimal_mask[local_offset:local_offset + niche_size]
        local_feas = flat_feasible_mask[local_offset:local_offset + niche_size]
        local_objs = flat_penalized_objectives[local_offset:local_offset + niche_size]

        local_fb_scores = _calculate_directional_fallback_scores(
            local_vals, local_feas, local_objs, noptimal_threshold, maximize, maximize_secondary
        )

        tourn_indices = np.empty(tourn_size, npintp)
        start_tourn = champ_count + elite_count
        for m in range(tourn_count):
            _draw_tournament_indices(tourn_indices, niche_size, rng)
            winner = _get_best_extreme(
                tourn_indices, local_vals, local_nopt, local_objs, maximize, maximize_secondary
            )
            if winner == -1:
                winner = utils.argm_with_indices(local_fb_scores, tourn_indices, False)
            out_flat_indices[start_tourn + m] = local_offset + winner


# =====================================================================
# Pareto-First Extreme Ranking Helpers
# =====================================================================


@njit
def _get_best_extreme(indices, dim_vals, noptimal_mask, penalized_objectives, maximize, maximize_secondary):
    """
    Returns the n-optimal index with the most extreme dim_val, tie-broken by best objective.
    Equivalent to Pareto-dominance with extreme-first tie-breaking when candidates are mutually non-dominated.
    """
    best_idx = -1
    best_val = npfloat(0.0)
    best_obj = npfloat(0.0)

    for idx in indices:
        if not noptimal_mask[idx]:
            continue
        val = dim_vals[idx]
        obj = penalized_objectives[idx]
        if best_idx == -1:
            best_idx, best_val, best_obj = idx, val, obj
        elif (maximize_secondary and val > best_val) or (not maximize_secondary and val < best_val):
            best_idx, best_val, best_obj = idx, val, obj
        elif val == best_val:
            if (maximize and obj > best_obj) or (not maximize and obj < best_obj):
                best_idx, best_obj = idx, obj

    return best_idx


@njit
def _sort_primary_then_secondary(primary_key, secondary_key, stable):
    """Sorts indices ascending by primary_key, breaking ties ascending by secondary_key."""
    order = _argsort_maybe_stable(primary_key, stable)
    n = len(order)
    i = 0
    while i < n:
        j = i + 1
        while j < n and primary_key[order[j]] == primary_key[order[i]]:
            j += 1
        if j - i > 1:
            block = order[i:j].copy()
            sec_vals = secondary_key[block]
            sec_order = _argsort_maybe_stable(sec_vals, stable)
            for k in range(j - i):
                order[i + k] = block[sec_order[k]]
        i = j
    return order


@njit
def _pareto_extreme_order(dim_vals, penalized_objectives, maximize, maximize_secondary, stable):
    """
    Peels 2D non-dominated fronts in (dim_vals, penalized_objectives), ordering each front
    from most extreme dim_val to least extreme.
    """
    n = len(dim_vals)
    x_key = -dim_vals if maximize_secondary else dim_vals
    c_key = -penalized_objectives if maximize else penalized_objectives

    remaining = _sort_primary_then_secondary(x_key, c_key, stable)
    rem_count = n
    ranked = np.empty(n, dtype=npintp)
    ranked_pos = 0
    next_rem = np.empty(n, dtype=npintp)

    while rem_count > 0:
        best_c = np.inf
        last_x = np.inf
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


# =====================================================================
# Private Helper Functions
# =====================================================================


@njit(inline="always")
def _assign_single_index(out_indices, target_idx, n, start_idx):
    out_indices[start_idx:start_idx + n] = target_idx


@njit(inline="always")
def _assign_multiple_indices(out_indices, target_indices, n, start_idx):
    for j in range(n):
        out_indices[start_idx + j] = target_indices[j]


@njit
def _argsort_maybe_stable(values, stable):
    order = np.argsort(values)
    if stable:
        _stabilize_sort(order, values)
    return order


@njit
def _select_champ(out_indices, selection_criterion, n, start_idx, maximize):
    index = utils.argm(selection_criterion, maximize)
    _assign_single_index(out_indices, index, n, start_idx)


@njit
def _find_lexicographic_target(indices, fitness, noptimal_mask, maximize_secondary):
    has_nopt = False
    target_fit = -np.inf if maximize_secondary else np.inf
    for idx in indices:
        if noptimal_mask[idx]:
            fit = fitness[idx]
            if not has_nopt:
                target_fit, has_nopt = fit, True
            elif (maximize_secondary and fit > target_fit) or (not maximize_secondary and fit < target_fit):
                target_fit = fit
    return has_nopt, target_fit


@njit
def _find_best_lexicographic_candidate(
    indices, fitness, noptimal_mask, penalized_objectives,
    maximize, maximize_secondary, target_fit, eff_epsilon,
):
    best_idx = -1
    best_obj = -np.inf if maximize else np.inf
    best_fit = target_fit

    for idx in indices:
        if not noptimal_mask[idx]:
            continue
        fit = fitness[idx]
        dist = (target_fit - fit) if maximize_secondary else (fit - target_fit)

        if dist <= eff_epsilon:
            obj = penalized_objectives[idx]
            if best_idx == -1:
                best_idx, best_obj, best_fit = idx, obj, fit
            else:
                obj_diff = (obj - best_obj) if maximize else (best_obj - obj)
                if obj_diff > 0.0:
                    best_idx, best_obj, best_fit = idx, obj, fit
                elif obj_diff == 0.0:
                    fit_diff = (fit - best_fit) if maximize_secondary else (best_fit - fit)
                    if fit_diff > 0.0:
                        best_idx, best_fit = idx, fit
    return best_idx


@njit
def _get_best_lexicographic(
    indices, fitness, noptimal_mask, penalized_objectives,
    maximize, maximize_secondary, epsilon_rel, epsilon_abs,
):
    has_nopt, target_fit = _find_lexicographic_target(indices, fitness, noptimal_mask, maximize_secondary)
    if not has_nopt:
        return -1

    eff_epsilon = abs(target_fit) * epsilon_rel + epsilon_abs
    return _find_best_lexicographic_candidate(
        indices, fitness, noptimal_mask, penalized_objectives,
        maximize, maximize_secondary, target_fit, eff_epsilon,
    )


@njit
def _calculate_lexicographic_scores(
    noptimal_fitness,
    noptimal_obj,
    maximize,
    maximize_secondary,
    eff_epsilon,
    target_fit,
):
    """Calculates sorting scores (lower is better) for local epsilon-lexicographic selection."""
    eff_eps = npfloat(eff_epsilon)
    if eff_eps <= npfloat(0.0):
        return (-noptimal_fitness if maximize_secondary else noptimal_fitness).astype(npfloat)

    s_key = -noptimal_obj if maximize else noptimal_obj
    s_min, s_max = s_key.min(), s_key.max()
    if s_max > s_min:
        s_norm = (s_key - s_min) / (s_max - s_min + npfloat(1e-12))
    else:
        s_norm = np.zeros_like(s_key)

    dist_from_target = (target_fit - noptimal_fitness) if maximize_secondary else (noptimal_fitness - target_fit)
    tier = np.floor(np.maximum(npfloat(0.0), dist_from_target - npfloat(1e-12) * eff_eps) / eff_eps)
    return (tier + (s_norm * npfloat(0.99))).astype(npfloat)


@njit
def _calculate_directional_fallback_scores(
    secondary_vals,
    feasible_mask,
    penalized_objectives,
    noptimal_threshold,
    maximize,
    maximize_secondary,
):
    """
    Fallback score (lower is better) when an extrema niche lacks n-optimal points:
    feasible points lie in [0, 2), infeasible points in [10, 12).
    """
    n = len(secondary_vals)
    scores = np.empty(n, dtype=npfloat)

    p_key = -secondary_vals if maximize_secondary else secondary_vals
    p_min, p_max = np.min(p_key), np.max(p_key)
    p_range = p_max - p_min

    excess = np.empty(n, dtype=npfloat)
    for i in range(n):
        diff = (noptimal_threshold - penalized_objectives[i]) if maximize else (
            penalized_objectives[i] - noptimal_threshold
        )
        excess[i] = diff if diff > npfloat(0.0) else npfloat(0.0)

    e_min, e_max = np.min(excess), np.max(excess)
    e_range = e_max - e_min

    eps = npfloat(1e-12)
    half = npfloat(0.5)
    for i in range(n):
        p_norm = (p_key[i] - p_min) / (p_range + eps) if p_range > npfloat(0.0) else npfloat(0.0)
        e_norm = (excess[i] - e_min) / (e_range + eps) if e_range > npfloat(0.0) else npfloat(0.0)
        infeas_offset = npfloat(0.0) if feasible_mask[i] else npfloat(10.0)
        scores[i] = infeas_offset + half * p_norm + half * e_norm

    return scores


@njit
def _select_champ_with_fallback(
    out_indices, fitness, noptimal_mask, penalized_objectives,
    n, start_idx, maximize, maximize_secondary, epsilon_rel, epsilon_abs,
):
    indices = np.arange(len(fitness))
    index = _get_best_lexicographic(
        indices, fitness, noptimal_mask, penalized_objectives,
        maximize, maximize_secondary, epsilon_rel, epsilon_abs,
    )
    if index == -1:
        index = utils.argm(penalized_objectives, maximize)
    _assign_single_index(out_indices, index, n, start_idx)


@njit
def _draw_tournament_indices(indices, ub, rng):
    for i in range(indices.size):
        indices[i] = rng.integers(0, ub)


@njit
def _select_tournament(out_indices, selection_criterion, n, tourn_size, start_idx, niche_size, rng, maximize):
    if n == 0:
        return
    indices = np.empty(tourn_size, npintp)
    for m in range(start_idx, start_idx + n):
        _draw_tournament_indices(indices, niche_size, rng)
        out_indices[m] = utils.argm_with_indices(selection_criterion, indices, maximize)


@njit
def _select_tournament_with_fallback(
    out_indices, fitness, noptimal_mask, penalized_objectives,
    n, tourn_size, start_idx, niche_size, rng,
    maximize, maximize_secondary, epsilon_rel, epsilon_abs,
):
    if n == 0:
        return
    indices = np.empty(tourn_size, npintp)
    for m in range(start_idx, start_idx + n):
        _draw_tournament_indices(indices, niche_size, rng)
        winner = _get_best_lexicographic(
            indices, fitness, noptimal_mask, penalized_objectives,
            maximize, maximize_secondary, epsilon_rel, epsilon_abs,
        )
        if winner == -1:
            winner = utils.argm_with_indices(penalized_objectives, indices, maximize)
        out_indices[m] = winner


@njit
def _stabilize_sort(indices, values):
    """Sorts blocks of equal values in-place by index for deterministic tie-breaking."""
    i = 1
    while i < len(indices):
        if values[indices[i]] == values[indices[i - 1]]:
            start_block = i - 1
            while i < len(indices) and values[indices[i]] == values[indices[start_block]]:
                i += 1
            indices[start_block:i].sort()
        else:
            i += 1


@njit
def _select_elite(out_indices, selection_criterion, n, start_idx, maximize, stable):
    if n == 0:
        return
    if n == len(selection_criterion):
        for j in range(start_idx, start_idx + n):
            out_indices[j] = j - start_idx
        return

    indices = np.empty(n, npintp)
    if stable:
        order = _argsort_maybe_stable(selection_criterion, True)
        indices[:] = order[-n:] if maximize else order[:n]
    else:
        if maximize:
            indices[:] = np.argpartition(selection_criterion, -n)[-n:]
        else:
            indices[:] = np.argpartition(selection_criterion, n)[:n]
    _assign_multiple_indices(out_indices, indices, n, start_idx)


@njit
def _select_elite_with_fallback(
    out_indices, fitness, noptimal_mask, penalized_objectives,
    n, start_idx, maximize, maximize_secondary, epsilon_rel, epsilon_abs, stable,
):
    if n == 0:
        return
    n_nopt = 0
    for i in range(len(noptimal_mask)):
        if noptimal_mask[i]:
            n_nopt += 1

    if n_nopt <= n:
        _select_elite(out_indices, penalized_objectives, n, start_idx, maximize, stable)
        return

    noptimal_indices = np.where(noptimal_mask)[0]
    noptimal_fitness = fitness[noptimal_indices]
    noptimal_obj = penalized_objectives[noptimal_indices]

    target_fit = np.max(noptimal_fitness) if maximize_secondary else np.min(noptimal_fitness)
    eff_epsilon = abs(target_fit) * epsilon_rel + epsilon_abs
    score = _calculate_lexicographic_scores(
        noptimal_fitness, noptimal_obj, maximize, maximize_secondary, eff_epsilon, target_fit
    )

    indices = np.empty(n, npintp)
    if stable:
        order = _argsort_maybe_stable(score, True)
        indices[:] = noptimal_indices[order[:n]]
    else:
        indices[:] = noptimal_indices[np.argpartition(score, n)[:n]]
    _assign_multiple_indices(out_indices, indices, n, start_idx)


# =====================================================================
# Fast Floating-Point Deduplication Helpers
# =====================================================================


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
def _append_unique(out, selected_count, sorted_order, pool_indices, flat_scaled_points, target_n):
    """Appends non-duplicate indices from sorted_order into out up to target_n."""
    for pos in range(len(sorted_order)):
        if selected_count == target_n:
            break
        cand_idx = pool_indices[sorted_order[pos]]
        cand_pt = flat_scaled_points[cand_idx]

        is_dup = False
        for s in range(selected_count):
            if is_duplicate_point(cand_pt, flat_scaled_points[out[s]]):
                is_dup = True
                break

        if not is_dup:
            out[selected_count] = cand_idx
            selected_count += 1
    return selected_count


@njit
def _fill_remaining(out, selected_count, sorted_order, pool_indices, target_n):
    """Wraps around already-selected (or ordered) indices if fewer than target_n unique points exist."""
    if selected_count >= target_n:
        return
    fallback_len = selected_count if selected_count > 0 else len(sorted_order)
    for rem in range(selected_count, target_n):
        if selected_count > 0:
            out[rem] = out[rem % fallback_len]
        else:
            out[rem] = pool_indices[sorted_order[rem % fallback_len]]
