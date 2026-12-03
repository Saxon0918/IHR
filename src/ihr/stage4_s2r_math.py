"""Canonical fixed-weight mathematics for S2r, independent of solver state.

Inputs use selected, standardized moment coordinates. These diagnostics do
not read graph metadata or certify global optimization or ideal integration.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_triangular


def _vector(value, name, size=None):
    a = np.asarray(value, dtype=float)
    if a.ndim != 1 or (size is not None and a.shape != (size,)) or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be a finite vector of the required dimension")
    return a


def _jacobian(value, size):
    a = np.asarray(value, dtype=float)
    if a.ndim != 2 or a.shape[0] != size or not a.shape[1] or not np.all(np.isfinite(a)):
        raise ValueError("J_s must be a finite p by d matrix")
    return a


def _symmetric(value, name, size=None):
    a = np.asarray(value, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or (size is not None and a.shape != (size, size)):
        raise ValueError(f"{name} must be square with the required dimension")
    if not np.all(np.isfinite(a)) or not np.allclose(a, a.T, rtol=1e-12, atol=1e-14):
        raise ValueError(f"{name} must be finite and symmetric")
    # Retain the supplied matrix: no ridge, spectral truncation or averaging.
    return a


def whiten_fixed_weight(W, optional_frozen_covariance=None, *, equivalence_tolerance=1e-10):
    """Factor the frozen W as R.T R; optional covariance is only a cross-check.

    The primary R always comes directly from W. A covariance factor is exposed
    only when it represents the same matrix to the stated relative tolerance.
    """
    w = _symmetric(W, "W")
    try:
        root = np.linalg.cholesky(w).T
    except np.linalg.LinAlgError as exc:
        raise ValueError("W must be positive definite") from exc
    error = np.linalg.norm(root.T @ root - w, ord=2) / max(1., np.linalg.norm(w, ord=2))
    result = {"root_weight": root, "R": root, "factor_relative_error": float(error),
              "weight": w.copy(), "weight_modified": False, "covariance_root": None,
              "covariance_equivalent": None}
    if optional_frozen_covariance is not None:
        c = _symmetric(optional_frozen_covariance, "covariance", len(w))
        try:
            l = np.linalg.cholesky(c)
        except np.linalg.LinAlgError as exc:
            raise ValueError("covariance must be positive definite") from exc
        r = solve_triangular(l, np.eye(len(c)), lower=True)
        delta = np.linalg.norm(r.T @ r - w, ord=2) / max(1., np.linalg.norm(w, ord=2))
        equivalent = bool(delta <= equivalence_tolerance)
        result.update(covariance_factor_relative_error=float(delta), covariance_equivalent=equivalent,
                      covariance_root=r if equivalent else None)
    return result


def canonical_objective_gradient(x_s, g_s, J_s, W):
    """Compute Q, its canonical gradient, and independent dot-product paths.

    SciPy residual=-z and jacobian=B have cost=Q/2 and gradient=canonical/2.
    longdouble calculations use the *same supplied* g/J and do not improve
    their integration accuracy. The platform mantissa is recorded explicitly.
    """
    x = _vector(x_s, "x_s")
    g = _vector(g_s, "g_s", len(x))
    j = _jacobian(J_s, len(x))
    whitening = whiten_fixed_weight(W)
    w, root = whitening["weight"], whitening["root_weight"]
    if len(w) != len(x):
        raise ValueError("W has the wrong moment dimension")
    r = x - g
    wr = w @ r
    q = float(r @ wr)
    grad = -2 * j.T @ wr
    z, b = root @ r, root @ j
    fq, fg = float(z @ z), -2 * b.T @ z
    # Explicitly sum frozen products in the widest native floating type.
    rl, wl, jl = r.astype(np.longdouble), w.astype(np.longdouble), j.astype(np.longdouble)
    wrl = np.sum(wl * rl[None, :], axis=1, dtype=np.longdouble)
    lq = np.sum(rl * wrl, dtype=np.longdouble)
    lg = -2 * np.sum(jl * wrl[:, None], axis=0, dtype=np.longdouble)
    return {"objective": q, "Q": q, "gradient": grad, "residual": r,
            "root_weight": root, "whitened_residual": z, "z": z,
            "whitened_jacobian": b, "B": b, "factor_objective": fq,
            "factor_gradient": fg, "scipy_cost": fq / 2,
            "factor_objective_abs_difference": abs(fq - q),
            "factor_gradient_max_difference": float(np.max(np.abs(fg - grad), initial=0.)),
            "longdouble_objective": float(lq), "longdouble_gradient": np.asarray(lg, dtype=float),
            "longdouble_objective_abs_difference": float(abs(lq - np.longdouble(q))),
            "longdouble_gradient_max_difference": float(np.max(np.abs(lg - grad.astype(np.longdouble)), initial=0.)),
            "longdouble_mantissa_bits": int(np.finfo(np.longdouble).nmant),
            "float64_mantissa_bits": int(np.finfo(float).nmant),
            "factor_relative_error": whitening["factor_relative_error"],
            "integration_error_assessed": False, "global_certified": False}


def _fixed_mask(genuinely_fixed, x, lower, upper):
    mask = lower == upper
    consistent = bool(np.all(x[mask] == lower[mask]))
    if genuinely_fixed is None:
        return mask, consistent
    if isinstance(genuinely_fixed, dict):
        mask = mask.copy()
        for key, value in genuinely_fixed.items():
            k = ("c", "v", "b").index(key) if isinstance(key, str) and key in ("c", "v", "b") else int(key)
            if not 0 <= k < len(x) or not np.isfinite(value) or not lower[k] <= value <= upper[k]:
                raise ValueError("genuinely fixed coordinate is invalid")
            mask[k] = True
            consistent = consistent and bool(x[k] == float(value))
    else:
        supplied = np.asarray(genuinely_fixed)
        if supplied.dtype != bool or supplied.shape != x.shape:
            raise ValueError("genuinely_fixed must be a boolean mask or fixed-value mapping")
        mask = mask | supplied
    return mask, consistent


def canonical_box_kkt(theta, gradient, lower, upper, *, genuinely_fixed=None,
                      tolerance=1e-6, boundary_atol=1e-8, gradient_step=None):
    """Canonical M=x-clip(x-grad), with only true equalities masked.

    Boundary labels do not change the mapping, and near-bound points are not
    snapped. Temporary search faces must never be passed as genuine equalities.
    A nonidentity step is rejected: S2r's canonical parameter scales are one.
    """
    x = _vector(theta, "theta")
    g = _vector(gradient, "gradient", len(x))
    lo, hi = _vector(lower, "lower", len(x)), _vector(upper, "upper", len(x))
    if np.any(lo > hi) or not np.isfinite(tolerance) or tolerance <= 0 or not np.isfinite(boundary_atol) or boundary_atol < 0:
        raise ValueError("invalid box or tolerance")
    if gradient_step is not None:
        step = np.asarray(gradient_step, dtype=float)
        if step.shape == (len(x), len(x)) and not np.array_equal(step, np.diag(np.diag(step))):
            raise ValueError("non-diagonal D requires a metric projection")
        if not (np.array_equal(step, np.ones(len(x))) or np.array_equal(step, np.eye(len(x)))):
            raise ValueError("canonical S2r gradient_step must be identity")
    fixed, consistent = _fixed_mask(genuinely_fixed, x, lo, hi)
    mapping = x - np.clip(x - g, lo, hi)
    mapping[fixed] = 0.
    norm = float(np.max(np.abs(mapping), initial=0.))
    feasible = bool(np.all(x >= lo) and np.all(x <= hi) and consistent)
    active_lower, active_upper = x <= lo + boundary_atol, x >= hi - boundary_atol
    sign = np.abs(g)
    sign[active_lower] = np.maximum(-g[active_lower], 0.)
    sign[active_upper] = np.maximum(g[active_upper], 0.)
    sign[fixed] = 0.
    active = np.zeros(len(x), dtype=int)
    active[active_lower], active[active_upper], active[fixed] = -1, 1, 2
    passed = feasible and norm <= tolerance
    return {"status": "ok" if passed else "kkt_not_satisfied", "passed": passed,
            "feasible": feasible, "fixed_consistent": consistent, "gradient": g.copy(),
            "canonical_gradient": g.copy(), "gradient_mapping": mapping, "mapping": mapping,
            "scaled_gradient_mapping": mapping.copy(), "projected_gradient_inf": norm,
            "active_lower": active_lower, "active_upper": active_upper, "active_mask": active,
            "fixed": fixed, "distance_to_lower": x - lo, "distance_to_upper": hi - x,
            "exact_zero": x == 0., "near_zero": np.abs(x) <= boundary_atol,
            "gradient_sign": np.sign(g), "sign_violation": sign,
            "sign_violation_inf": float(np.max(sign, initial=0.)),
            "tolerance": float(tolerance), "atol": float(tolerance), "boundary_atol": float(boundary_atol),
            "parameter_scales": np.ones(len(x)), "is_necessary_condition_only": True,
            "global_certified": False}


def _spectrum(a, rank_rtol):
    singular = np.linalg.svd(a, compute_uv=False)
    rank = int(np.count_nonzero(singular > rank_rtol * singular[0])) if singular.size and singular[0] else 0
    full = rank == a.shape[1]
    condition = float(singular[0] / singular[-1]) if full and singular.size else (1. if a.shape[1] == 0 else float("inf"))
    return {"singular_values": singular, "rank": rank, "columns": a.shape[1],
            "condition_number": condition, "full_column_rank": full}


def schur_diagnostic(H, gradient=None, *, target_index=2, interior=True, rank_rtol=1e-10):
    """Stable local quadratic profiling, equations 12-13, with weak refusal."""
    h = _symmetric(H, "H")
    d = len(h)
    if not -d <= target_index < d or not 0 < rank_rtol < 1:
        raise ValueError("invalid target index or rank tolerance")
    k = target_index % d
    nuisance = [i for i in range(d) if i != k]
    out = {"status": "not_available", "schur_curvature": None, "target_step": None,
           "nuisance_derivative": None, "target_index": k, "global_certified": False,
           "is_statistical_information_certificate": False}
    if not interior:
        return {**out, "reason": "boundary_requires_joint_constrained_subproblem"}
    a = h[np.ix_(nuisance, nuisance)]
    eigenvalues, vectors = np.linalg.eigh(a)
    threshold = rank_rtol * max(1., np.linalg.norm(h, 2))
    if eigenvalues.size and eigenvalues[0] <= threshold:
        return {**out, "reason": "nuisance_not_reliably_positive_definite", "nuisance_eigenvalues": eigenvalues}
    cross = h[nuisance, k]
    solve_cross = vectors @ ((vectors.T @ cross) / eigenvalues) if nuisance else np.empty(0)
    curvature = float(h[k, k] - cross @ solve_cross)
    out.update(schur_curvature=curvature, nuisance_derivative=-solve_cross,
               nuisance_eigenvalues=eigenvalues, curvature_threshold=threshold)
    if curvature <= threshold:
        return {**out, "reason": "schur_curvature_not_reliably_positive"}
    out.update(status="ok", reason=None)
    if gradient is not None:
        grad = _vector(gradient, "gradient", d)
        solve_grad = vectors @ ((vectors.T @ grad[nuisance]) / eigenvalues) if nuisance else np.empty(0)
        effective = float(grad[k] - cross @ solve_grad)
        out.update(effective_gradient=effective, target_step=-effective / curvature)
    return out


def whitened_geometry(J_s, W, active_set=None, optional_Hessian=None, *, gradient=None, rank_rtol=1e-10):
    """Report unweighted, whitened and free-column geometry separately."""
    w = _symmetric(W, "W")
    j = _jacobian(J_s, len(w))
    root = whiten_fixed_weight(w)["root_weight"]
    b = root @ j
    d = j.shape[1]
    if active_set is None:
        active = np.zeros(d, dtype=bool)
    elif isinstance(active_set, dict):
        active = np.asarray(active_set["active_lower"]) | np.asarray(active_set["active_upper"]) | np.asarray(active_set.get("fixed", np.zeros(d, dtype=bool)))
    else:
        active = np.asarray(active_set) != 0
    if active.shape != (d,):
        raise ValueError("active_set has the wrong parameter dimension")
    hgn = 2 * b.T @ b
    weighted = _spectrum(b, rank_rtol)
    result = {"W_eigenvalues": np.linalg.eigvalsh(w), "W_condition_number": float(np.linalg.cond(w)),
              "J": _spectrum(j, rank_rtol), "B": weighted, "B_free": _spectrum(b[:, ~active], rank_rtol),
              "free_mask": ~active, "H_GN": hgn, "H_GN_eigenvalues": np.linalg.eigvalsh(hgn),
              "H_GN_condition_number": weighted["condition_number"] ** 2,
              "GN_schur": schur_diagnostic(hgn, gradient, target_index=d - 1, interior=not np.any(active), rank_rtol=rank_rtol),
              "free_space_is_not_full_critical_cone": True, "strong_convexity_certified": False,
              "global_certified": False}
    if optional_Hessian is not None:
        h = _symmetric(optional_Hessian, "Hessian", d)
        result.update(H_Q=h, H_Q_eigenvalues=np.linalg.eigvalsh(h), residual_curvature=h - hgn,
                      full_schur=schur_diagnostic(h, gradient, target_index=d - 1, interior=not np.any(active), rank_rtol=rank_rtol))
    return result


def finite_difference_hessian(theta, gradient_callback, lower, upper, *, step=1e-4):
    """Two step sizes, centered/second-order one-sided feasible differences.

    This measures local curvature only. No sampled Hessian spectrum establishes
    the region-wide constants required by the parameter-error bounds.
    """
    x = _vector(theta, "theta")
    lo, hi = _vector(lower, "lower", len(x)), _vector(upper, "upper", len(x))
    if np.any(x < lo) or np.any(x > hi) or np.any(lo > hi) or not np.isfinite(step) or step <= 0:
        raise ValueError("invalid feasible point, box or difference step")
    evaluations = 0
    def evaluate(y):
        nonlocal evaluations
        if np.any(y < lo) or np.any(y > hi):
            raise ArithmeticError("finite-difference point left the public box")
        evaluations += 1
        return _vector(gradient_callback(y), "callback gradient", len(x))
    g0 = evaluate(x)
    def calculate(factor):
        hessian, modes, steps = np.full((len(x), len(x)), np.nan), [], []
        for k in range(len(x)):
            h = step * factor * max(1., abs(x[k]))
            left, right = x[k] - lo[k], hi[k] - x[k]
            direction = np.eye(len(x))[k]
            if left >= h and right >= h:
                hessian[:, k] = (evaluate(x + h * direction) - evaluate(x - h * direction)) / (2 * h)
                modes.append("central")
            elif max(left, right) > 0:
                sign = 1 if right >= left else -1
                h = min(h, max(left, right) / 2)
                if h <= np.finfo(float).eps * max(1., abs(x[k])):
                    modes.append("step_unresolved"); steps.append(h); continue
                hessian[:, k] = sign * (-3 * g0 + 4 * evaluate(x + sign * h * direction) - evaluate(x + sign * 2 * h * direction)) / (2 * h)
                modes.append("forward" if sign == 1 else "backward")
            else:
                modes.append("fixed_unavailable")
            steps.append(h)
        return hessian, modes, np.asarray(steps)
    first, modes, steps = calculate(1.)
    second, modes_half, steps_half = calculate(.5)
    finite = bool(np.all(np.isfinite(second)))
    symmetric = (second + second.T) / 2
    return {"status": "ok" if finite else "incomplete", "raw_hessian": second,
            "hessian": symmetric, "raw_hessian_coarse": first, "modes": modes_half,
            "steps": steps_half, "coarse_modes": modes, "coarse_steps": steps,
            "antisymmetry_inf": float(np.linalg.norm(second - second.T, np.inf)) if finite else None,
            "step_sensitivity_inf": float(np.linalg.norm(second - first, np.inf)) if finite else None,
            "eigenvalues": np.linalg.eigvalsh(symmetric) if finite else None,
            "gradient_evaluations": evaluations, "strong_convexity_certified": False,
            "global_certified": False}


def conditional_parameter_error_bounds(gradient, *, mapping=None, gamma=None, lipschitz=None,
                                        step=1., verified_region=False, objective_gap=None,
                                        optimum_certified=False, problem_kind=None):
    """Equations 9-11, conditional on explicitly supplied verified assumptions.

    Local numerical Hessians, GN eigenvalues and an empirical REF gap are not
    accepted as certificates. ``verified_region`` is a caller assertion whose
    external justification must be kept with the research record.
    """
    g = _vector(gradient, "gradient")
    kind = ("box" if mapping is not None else "interior") if problem_kind is None else problem_kind
    if kind not in ("interior", "box"):
        raise ValueError("problem_kind must be interior or box")
    out = {"status": "not_certified", "interior_bound": None, "boundary_bound": None,
           "objective_gap_bound": None, "global_certified": False,
           "problem_kind": kind, "assumptions_verified_by_caller": bool(verified_region)}
    if not verified_region or gamma is None or not np.isfinite(gamma) or gamma <= 0:
        return {**out, "reason": "region_strong_convexity_not_verified"}
    if kind == "interior":
        out.update(status="conditional_on_verified_region", interior_bound=float(np.linalg.norm(g) / gamma),
                   reason="interior_bound_requires_internal_stationary_optimum")
    elif mapping is not None:
        m = _vector(mapping, "mapping", len(g))
        if lipschitz is not None and np.isfinite(lipschitz) and lipschitz >= gamma and np.isfinite(step) and step > 0:
            out["boundary_bound"] = float((1 + (1 / step + lipschitz) / gamma) * np.linalg.norm(m))
            out.update(status="conditional_on_verified_region", reason="box_bound_uses_verified_gamma_and_L")
        else:
            out["reason"] = "region_Lipschitz_constant_or_step_not_verified"
    else:
        out["reason"] = "box_projected_displacement_not_supplied"
    if optimum_certified and objective_gap is not None and np.isfinite(objective_gap) and objective_gap >= 0:
        out["objective_gap_bound"] = float(np.sqrt(2 * objective_gap / gamma))
        out["status"] = "conditional_on_verified_region"
    return out


def quadrature_error_propagation(x_s, g_low, J_low, g_high, J_high, W, *, theta=None, lower=None, upper=None):
    """Exact finite-order differences and bounds (14)-(16), never ideal-error bounds."""
    high = canonical_objective_gradient(x_s, g_high, J_high, W)
    low = canonical_objective_gradient(x_s, g_low, J_low, W)
    dg = np.asarray(g_low, dtype=float) - np.asarray(g_high, dtype=float)
    dj = np.asarray(J_low, dtype=float) - np.asarray(J_high, dtype=float)
    w, root = np.asarray(W, dtype=float), high["root_weight"]
    rh, jh = high["residual"], np.asarray(J_high, dtype=float)
    expanded = -2 * (dj.T @ w @ rh - jh.T @ w @ dg - dj.T @ w @ dg)
    actual = low["gradient"] - high["gradient"]
    rnorm, dgnorm = np.linalg.norm(root @ rh), np.linalg.norm(root @ dg)
    djnorm, jnorm = np.linalg.norm(root @ dj, 2), np.linalg.norm(root @ jh, 2)
    bound = 2 * (djnorm * rnorm + jnorm * dgnorm + djnorm * dgnorm)
    result = {"gradient_difference": actual, "expanded_gradient_difference": expanded,
              "gradient_identity_max_error": float(np.max(np.abs(actual - expanded), initial=0.)),
              "gradient_difference_norm2": float(np.linalg.norm(actual)), "gradient_norm2_bound": float(bound),
              "objective_abs_difference": abs(low["objective"] - high["objective"]),
              "objective_abs_difference_bound": float(2 * rnorm * dgnorm + dgnorm ** 2),
              "weighted_delta_g_norm2": float(dgnorm), "weighted_delta_J_norm2": float(djnorm),
              "ideal_integration_error_certified": False, "comparison_scope": "supplied_two_orders_only"}
    if theta is not None:
        x = _vector(theta, "theta", len(actual))
        lo, hi = _vector(lower, "lower", len(x)), _vector(upper, "upper", len(x))
        ml = x - np.clip(x - low["gradient"], lo, hi)
        mh = x - np.clip(x - high["gradient"], lo, hi)
        result.update(mapping_difference_norm2=float(np.linalg.norm(ml - mh)),
                      mapping_difference_norm2_bound=float(np.linalg.norm(actual)),
                      mapping_difference_inf=float(np.max(np.abs(ml - mh), initial=0.)),
                      mapping_difference_inf_bound=float(np.max(np.abs(actual), initial=0.)))
    return result


def paired_displacement_diagnostic(old_hashes, new_hashes, old, new, truth, *, lower=0., upper=4.):
    """EVAL-only paired loss identities and full-denominator missing sensitivity.

    Deliberately rejects permuted/duplicated IDs, rather than silently joining
    results in an order that could hide a graph pairing mistake.
    """
    ids, new_ids = list(old_hashes), list(new_hashes)
    if not ids or ids != new_ids or len(set(ids)) != len(ids):
        raise ValueError("graph hashes must be unique and identically ordered")
    size = len(ids)
    old, new = np.asarray(old, dtype=float), np.asarray(new, dtype=float)
    target = _vector(truth, "truth", size)
    if old.shape != (size,) or new.shape != (size,) or not lower < upper or not np.isfinite(lower + upper):
        raise ValueError("invalid paired vectors or public bounds")
    if np.any(target < lower) or np.any(target > upper):
        raise ValueError("truth lies outside the declared loss-sensitivity box")
    defined_old, defined_new = np.isfinite(old), np.isfinite(new)
    for values, defined in ((old, defined_old), (new, defined_new)):
        if np.any(values[defined] < lower) or np.any(values[defined] > upper):
            raise ValueError("defined output lies outside the public box")
    paired = defined_old & defined_new
    eo, en, delta = old[paired] - target[paired], new[paired] - target[paired], new[paired] - old[paired]
    squared_delta = en ** 2 - eo ** 2
    expansion = 2 * eo * delta + delta ** 2
    maximum = np.maximum(np.abs(lower - target), np.abs(upper - target))
    def intervals(values, defined, power):
        loss = np.zeros(size)
        loss[defined] = np.abs(values[defined] - target[defined]) ** power
        return loss, loss + (~defined) * maximum ** power
    old_abs_lo, old_abs_hi = intervals(old, defined_old, 1)
    new_abs_lo, new_abs_hi = intervals(new, defined_new, 1)
    old_sq_lo, old_sq_hi = intervals(old, defined_old, 2)
    new_sq_lo, new_sq_hi = intervals(new, defined_new, 2)
    complete = bool(np.all(paired))
    result = {"planned": size, "old_defined": int(np.sum(defined_old)), "new_defined": int(np.sum(defined_new)),
              "paired_defined": int(np.sum(paired)), "complete_population_identity": complete,
              "delta": delta, "paired_hashes": [h for h, keep in zip(ids, paired) if keep],
              "squared_error_identity_max_error": float(np.max(np.abs(squared_delta - expansion), initial=0.)),
              "absolute_error_change": np.abs(en) - np.abs(eo), "absolute_error_displacement_bound": np.abs(delta),
              "squared_error_change": squared_delta, "squared_error_expansion": expansion,
              "MAE_change_full_denominator_interval": [float(np.mean(new_abs_lo - old_abs_hi)), float(np.mean(new_abs_hi - old_abs_lo))],
              "MSE_change_full_denominator_interval": [float(np.mean(new_sq_lo - old_sq_hi)), float(np.mean(new_sq_hi - old_sq_lo))],
              "MAE_change": None, "MSE_change": None, "MAE_displacement_bound": None,
              "MSE_displacement_bound": None, "independence_assumed": False,
              "scope": "post_fit_EVAL_only", "same_objective_assumed": False}
    if complete:
        mse_old, mean_delta_sq = float(np.mean(eo ** 2)), float(np.mean(delta ** 2))
        result.update(MAE_change=float(np.mean(np.abs(en)) - np.mean(np.abs(eo))),
                      MSE_change=float(np.mean(en ** 2) - mse_old), MAE_displacement_bound=float(np.mean(np.abs(delta))),
                      MSE_displacement_bound=float(2 * np.sqrt(mse_old * mean_delta_sq) + mean_delta_sq))
    return result
