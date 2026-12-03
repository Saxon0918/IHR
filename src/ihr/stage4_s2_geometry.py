"""Finite-moment feasibility, exact mean elimination and exploratory profiles.

Necessary moment inequalities constrain exact roots only. They must never
truncate a minimum-distance estimator which permits a mean residual. Finite
scans below report discovered roots and explicitly do not certify globality.
"""
from __future__ import annotations

from functools import lru_cache
from math import comb, exp, expm1, isfinite, log, log1p, sqrt
import time
import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import brentq, least_squares, minimize_scalar
from scipy.special import expit, logsumexp, roots_hermitenorm


def _n(n):
    if isinstance(n, (bool, np.bool_)) or int(n) != n or n < 3:
        raise ValueError("n must be an integer >=3")
    return int(n)


def _m(n, m):
    if isinstance(m, (bool, np.bool_)) or int(m) != m or not 0 <= m <= n - 1:
        raise ValueError("absence m must be an integer in [0,n-1]")
    return int(m)


def public_parameter_bounds(n, public_bounds=None):
    """Read the common finite (c,v,b) box without accepting latent metadata."""
    n = _n(n)
    defaults = np.array([[-8., 5.], [0., 6.25], [0., min(4., comb(n - 1, 2))]])
    if public_bounds is None:
        return defaults[:, 0].copy(), defaults[:, 1].copy()
    bounds = public_bounds
    if isinstance(bounds, dict):
        bounds = bounds.get("parameter_bounds", bounds.get("bounds", bounds))
    if isinstance(bounds, dict):
        if "lower" in bounds and "upper" in bounds:
            array = np.column_stack((bounds["lower"], bounds["upper"]))
        else:
            array = np.array([bounds.get(name, bounds.get(name + "_bounds", defaults[k]))
                              for k, name in enumerate(("c", "v", "b"))], dtype=float)
    else:
        array = np.asarray(bounds, dtype=float)
        if array.shape == (2, 3):
            array = array.T
    array = np.asarray(array, dtype=float)
    if array.shape != (3, 2) or not np.all(np.isfinite(array)) or np.any(array[:, 0] >= array[:, 1]):
        raise ValueError("public bounds must be three finite lower/upper pairs")
    if array[1, 0] < 0 or array[2, 0] < 0 or array[2, 1] > comb(n - 1, 2):
        raise ValueError("public v/b box is outside the model domain")
    return array[:, 0].copy(), array[:, 1].copy()


@lru_cache(maxsize=12)
def _normal_rule(Q):
    if isinstance(Q, bool) or int(Q) != Q or not 2 <= Q <= 256:
        raise ValueError("quadrature_order must be an integer in [2,256]")
    nodes, weights = hermgauss(int(Q))
    return sqrt(2.) * nodes, weights / sqrt(np.pi)


@lru_cache(maxsize=12)
def _background_normal_rule(requested_Q):
    """Dense stable 1D rule only; the A_m Q**2 rule is unchanged."""
    if isinstance(requested_Q, (bool, np.bool_)) or int(requested_Q) != requested_Q or not 2 <= requested_Q <= 512:
        raise ValueError("background quadrature_order must be an integer in [2,512]")
    effective_Q = min(512, 2 * int(requested_Q))
    nodes, weights = roots_hermitenorm(effective_Q)
    weights = weights / sqrt(2 * np.pi)
    keep = weights > 0
    nodes, weights = nodes[keep], weights[keep]
    weights = weights / weights.sum()
    nodes.setflags(write=False)
    weights.setflags(write=False)
    return nodes, weights, effective_Q


def background_missing_probability(alpha, v, quadrature_order=64):
    """s and matching derivatives using N(0,2v), at min(512,2*requested Q).

    The inexpensive background reduction shares the population convention.
    For positive v its derivative differentiates that same finite rule;
    the heat form is used at/near zero to avoid odd cancellation.
    """
    if not isfinite(alpha) or not isfinite(v) or v < 0:
        raise ValueError("finite alpha and nonnegative finite v are required")
    z, weights, effective_Q = _background_normal_rule(quadrature_order)
    if v == 0:
        lp, ld = float(-np.logaddexp(0., -alpha)), float(-np.logaddexp(0., alpha))
        p, missing = exp(lp), exp(ld)
        prime = exp(lp + ld)
        s, dc, dv = missing, -prime, -prime * (1 - 2 * p)
    else:
        eta = alpha + sqrt(2.) * sqrt(v) * z
        lp, ld = -np.logaddexp(0., -eta), -np.logaddexp(0., eta)
        p, prime = np.exp(lp), np.exp(lp + ld)
        s = exp(min(0., float(logsumexp(np.log(weights) + ld))))
        dc = -float(weights @ prime)
        dv = (-float(weights @ (prime * (1 - 2 * p))) if v < 1e-8 else
              -float(weights @ (prime * z)) / (sqrt(2.) * sqrt(v)))
    return {"s": s, "s_alpha": dc, "s_v": dv,
            "v_derivative_method": "Gaussian_heat_pair_identity" if v < 1e-8 else "chain_derivative_of_effective_1d_rule",
            "Q": quadrature_order, "background_requested_Q": quadrature_order,
            "background_effective_Q": effective_Q, "background_actual_nodes": 1 if v == 0 else len(z)}


def solve_alpha_given_projected_mean(n, mu, v, b, public_bounds=None, *,
                                      quadrature_order=64, atol=1e-12, xtol=1e-12,
                                      allow_closure=False):
    """Unique finite mean root when it exists inside the declared c box.

    Degenerate complete/empty projections, q=0, closure-only roots and roots
    outside the finite box have explicit states; none is silently clipped.
    """
    n = _n(n)
    if not all(isfinite(float(x)) for x in (mu, v, b)) or v < 0 or not 0 <= b <= comb(n - 1, 2):
        raise ValueError("invalid finite mean/model coordinates")
    lo, hi = public_parameter_bounds(n, public_bounds)
    K, N = comb(n - 1, 2), n - 2
    q, u = 1 - b / K, 1 - mu / (n - 1)
    out = {"status": None, "n": n, "mu": float(mu), "v": float(v), "b": float(b),
           "u": u, "q": q, "alpha": None, "c": None, "theta": None,
           "finite_root": False, "closure": False, "Q": quadrature_order,
           "background_requested_Q": quadrature_order, "background_effective_Q": min(512, 2 * quadrature_order),
           "absence_Q2_rule_changed": False}
    if not 0 <= u <= 1:
        return {**out, "status": "invalid_projected_mean"}
    if q == 0:
        return {**out, "status": "saturated_projection_unidentified" if u == 0 else "infeasible_mean",
                "v_identified": False}
    if u == 0:
        return {**out, "status": "complete_graph_background_limit", "limit_alpha": np.inf}
    log_s = log(u) - N * log1p(-b / K)
    if log_s > atol:
        return {**out, "status": "infeasible_mean", "log_target_s": log_s}
    if log_s >= -atol:
        return {**out, "status": "zero_background_closure" if allow_closure else "closure_only",
                "closure": True, "limit_alpha": -np.inf, "v_identified": False,
                "target_s": 1., "log_target_s": log_s}
    target = exp(log_s)
    out.update(target_s=target, log_target_s=log_s,
               exact_mean_b_upper=-K * expm1(log(u) / N))
    if not lo[1] <= v <= hi[1] or not lo[2] <= b <= hi[2]:
        return {**out, "status": "outside_public_box"}
    shift = log(n - 1)
    fun = lambda c: background_missing_probability(float(c - shift), v, quadrature_order)["s"] - target
    fl, fh = fun(lo[0]), fun(hi[0])
    if fl < -atol or fh > atol:
        return {**out, "status": "alpha_outside_box", "box_residuals": [fl, fh],
                "outside_direction": "below" if fl < 0 else "above"}
    if abs(fl) <= atol:
        c = float(lo[0])
    elif abs(fh) <= atol:
        c = float(hi[0])
    else:
        c = float(brentq(fun, lo[0], hi[0], xtol=xtol, rtol=max(4 * np.finfo(float).eps, xtol)))
    alpha = c - shift
    s = background_missing_probability(alpha, v, quadrature_order)
    qN = exp(N * log1p(-b / K))
    mu_c = -(n - 1) * qN * s["s_alpha"]
    mu_v = -(n - 1) * qN * s["s_v"]
    mu_b = (n - 1) * s["s"] * N * exp((N - 1) * log1p(-b / K)) / K
    return {**out, "status": "ok", "alpha": alpha, "c": c,
            "theta": np.array([c, v, b]), "finite_root": True,
            "mean_residual": (n - 1) * (1 - s["s"] * qN) - mu,
            "background_a": (n - 1) * (1 - s["s"]),
            "mu_jacobian": np.array([mu_c, mu_v, mu_b]),
            "alpha_v_at_fixed_mu": -mu_v / mu_c,
            "alpha_b_at_fixed_mu": -mu_b / mu_c,
            "at_c_lower": bool(c == lo[0]), "at_c_upper": bool(c == hi[0])}


def two_absence_inequalities(n, m1, m2, A1, A2, b=None, *, tolerance=1e-12):
    """Two-A necessary inequalities; require 1<=m1<m2<=n-1.

    Log slacks are positive when the corresponding inequality is satisfied.
    Zero empirical values are explicitly distinguished from finite log roots.
    """
    n, m1, m2 = _n(n), _m(n, m1), _m(n, m2)
    if not 1 <= m1 < m2:
        raise ValueError("two-A inequalities require 1 <= m1 < m2")
    if not all(isfinite(float(a)) and 0 <= a <= 1 for a in (A1, A2)):
        raise ValueError("A values must be probabilities")
    r, D = m2 / m1, m2 * (m2 - m1) / 2
    B1, B2 = m1 * (n - 2) - comb(m1, 2), m2 * (n - 2) - comb(m2, 2)
    out = {"m1": m1, "m2": m2, "r": r, "D": D, "B_difference": B2 - B1,
           "status": "ok", "necessary_only": True, "q_lower": None}
    if A1 == 0 or A2 == 0:
        return {**out, "status": "degenerate_zero" if A1 == A2 else "infeasible_zero",
                "finite_positive_root": False}
    log_lower = (r * log(A1) - log(A2)) / D
    if B2 > B1:
        log_lower = max(log_lower, (log(A2) - log(A1)) / (B2 - B1))
    elif A2 > A1 + tolerance:
        return {**out, "status": "infeasible", "reason": "upper_A_monotonicity"}
    out.update(log_q_lower=log_lower, q_lower=exp(log_lower) if log_lower < 700 else np.inf)
    if log_lower > tolerance:
        out["status"] = "infeasible"
    if b is not None:
        K = comb(n - 1, 2)
        if not isfinite(b) or not 0 <= b <= K:
            raise ValueError("invalid b")
        if b == K:
            return {**out, "status": "q_zero_degenerate", "finite_positive_root": False}
        lq = log1p(-b / K)
        lower_slack = log(A2) - r * log(A1) + D * lq
        upper_slack = log(A1) + (B2 - B1) * lq - log(A2)
        out.update(lower_log_slack=lower_slack, upper_log_slack=upper_slack,
                   satisfied=bool(min(lower_slack, upper_slack) >= -tolerance))
    return out


def absence_feasibility_bounds(n, mu, A_by_m, *, tolerance=1e-12):
    """Necessary b bounds for exact matching of mean and supplied A moments.

    m=0 is constant and m=1 is the mean complement, hence neither provides
    another identification direction. These are not probabilistic bounds on
    a parameter based on a noisy empirical mean.
    """
    n = _n(n)
    if not isfinite(mu):
        raise ValueError("mu must be finite")
    u, K, N = 1 - mu / (n - 1), comb(n - 1, 2), n - 2
    entries = sorted((_m(n, m), float(A)) for m, A in A_by_m.items())
    if any(not isfinite(A) or not 0 <= A <= 1 for _, A in entries):
        raise ValueError("absence moments must lie in [0,1]")
    out = {"status": "ok", "feasible_necessary": True, "u": u,
           "q_lower": None, "b_lower": 0., "b_upper": None,
           "constraints": [], "violations": [], "redundant_m": [],
           "scope": "exact_moment_matching_only", "sufficient": False}
    if not 0 <= u <= 1:
        return {**out, "status": "infeasible", "feasible_necessary": False,
                "violations": ["invalid_projected_mean"]}
    if u in (0., 1.):
        expected = lambda m: 1. if m == 0 or u == 1 else 0.
        bad = [m for m, A in entries if abs(A - expected(m)) > tolerance]
        return {**out, "status": "degenerate_mean" if not bad else "infeasible",
                "feasible_necessary": not bad, "q_lower": 0. if u == 0 else 1.,
                "b_upper": float(K) if u == 0 else 0., "violations": bad,
                "finite_mean_root": False}
    lu = log(u)
    logq = lu / N
    out["constraints"].append({"kind": "mean", "log_q_lower": logq})
    positive = []
    for m, A in entries:
        if m == 0:
            out["redundant_m"].append(m)
            if abs(A - 1) > tolerance:
                out["violations"].append("A0_not_one")
            continue
        if m == 1:
            out["redundant_m"].append(m)
            if abs(A - u) > tolerance:
                out["violations"].append("A1_not_mean_complement")
        if A == 0:
            out["violations"].append(f"A{m}_zero_no_finite_match")
            continue
        positive.append((m, A))
        la, E = log(A), m * N - comb(m, 2) - N
        if la < m * lu - tolerance:
            out["violations"].append(f"A{m}_below_u_power")
        if m > 1:
            bound = (m * lu - la) / comb(m, 2)
            logq = max(logq, bound)
            out["constraints"].append({"kind": "Jensen", "m": m, "log_q_lower": bound})
        if E > 0:
            bound = (la - lu) / E
            logq = max(logq, bound)
            out["constraints"].append({"kind": "bounded_Y", "m": m, "log_q_lower": bound})
        elif A > u + tolerance:
            out["violations"].append(f"A{m}_above_u")
    for i, (m1, A1) in enumerate(positive):
        for m2, A2 in positive[i + 1:]:
            check = two_absence_inequalities(n, m1, m2, A1, A2, tolerance=tolerance)
            out["constraints"].append({"kind": "two_A", **check})
            if check["status"] != "ok":
                out["violations"].append(f"two_A_{m1}_{m2}")
            if check.get("log_q_lower") is not None:
                logq = max(logq, check["log_q_lower"])
    if logq > tolerance:
        out["violations"].append("required_q_exceeds_one")
    out.update(log_q_lower=logq, q_lower=exp(logq) if logq < 700 else np.inf,
               b_upper=float(-K * expm1(logq)) if logq <= tolerance else None)
    if out["violations"]:
        out.update(status="infeasible", feasible_necessary=False)
    return out


def uniform_two_moment_inverse(n, mu, A_m, m, public_bounds=None, *,
                                tolerance=1e-12, allow_closure=False):
    """Analytic v=0 inverse, with illegal coordinates reported rather than clipped."""
    n, m = _n(n), _m(n, m)
    if not isfinite(mu) or not isfinite(A_m) or not 0 <= A_m <= 1:
        raise ValueError("finite mean and absence probability required")
    u, K, N = 1 - mu / (n - 1), comb(n - 1, 2), n - 2
    out = {"status": None, "finite_root": False, "theta": None,
           "alpha": None, "c": None, "v": 0., "b": None, "m": m,
           "roundoff_adjustments": []}
    if m < 2:
        expected = 1. if m == 0 else u
        return {**out, "status": "redundant_absence_moment" if abs(A_m - expected) <= tolerance else "infeasible",
                "rank_deficient": True}
    if not 0 < u < 1 or not 0 < A_m <= 1:
        return {**out, "status": "degenerate_mean_or_absence"}
    lq = (m * log(u) - log(A_m)) / comb(m, 2)
    if lq > tolerance:
        return {**out, "status": "infeasible", "reason": "negative_b", "log_q": lq}
    if lq > 0:
        lq = 0.
        out["roundoff_adjustments"].append("log_q_to_zero_within_tolerance")
    b = float(-K * expm1(lq))
    ls = log(u) - N * lq
    if ls > tolerance:
        return {**out, "status": "infeasible", "reason": "background_missing_probability_exceeds_one", "b": b}
    if ls >= -tolerance:
        return {**out, "status": "zero_background_closure" if allow_closure else "closure_only",
                "b": b, "limit_alpha": -np.inf, "v_identified": False}
    alpha = log(-expm1(ls)) - ls
    c = alpha + log(n - 1)
    lo, hi = public_parameter_bounds(n, public_bounds)
    if not lo[0] <= c <= hi[0] or not lo[1] <= 0 <= hi[1] or not lo[2] <= b <= hi[2]:
        return {**out, "status": "outside_public_box", "b": b, "alpha": alpha, "c": c}
    return {**out, "status": "ok", "finite_root": True, "alpha": alpha, "c": c, "b": b,
            "q": exp(lq), "s": exp(ls), "theta": np.array([c, 0., b])}


def true_weighted_triangle_response(n, m, b, background_integral=1.):
    """Fixed-background true C mass, derivative and its finite-n peak.

    background_integral is E[H0**m], independent of b. This does not assert a
    peak or monotonicity for the total C moment or a mean/A profile.
    """
    n = _n(n)
    if int(m) != m or not 0 <= m <= n - 3:
        raise ValueError("triangle m must be in [0,n-3]")
    K, m = comb(n - 1, 2), int(m)
    if not isfinite(b) or not 0 <= b <= K or not isfinite(background_integral) or not 0 <= background_integral <= 1:
        raise ValueError("invalid b or background_integral")
    F = 3 * m * (n - 3) - 3 * comb(m, 2)
    q = 1 - b / K
    qF = q ** F
    derivative = background_integral * (qF - b * F / K * q ** (F - 1)) if F else background_integral
    return {"true_mass": b * qF * background_integral, "derivative": derivative, "F": F,
            "peak_b": K / (F + 1) if F else None,
            "strict_internal_peak": bool(F and background_integral > 0),
            "fixed_background_only": True, "total_C_monotonicity_claim": False}


def eliminated_jacobian(J, *, mean_row=0, a_row=1, c_row=2, tolerance=1e-10):
    """Schur mean elimination, determinant identity and dC/db at fixed mu,A."""
    j = np.asarray(J, dtype=float)
    if j.ndim != 2 or j.shape[1] != 3 or not np.all(np.isfinite(j)):
        raise ValueError("J must be a finite p by 3 (c,v,b) Jacobian")
    if max(mean_row, a_row, c_row) >= len(j) or min(mean_row, a_row, c_row) < 0:
        raise ValueError("row index outside J")
    mu = j[mean_row]
    if abs(mu[0]) <= tolerance * max(1., np.linalg.norm(mu)):
        return {"status": "weak_mean_direction", "reduced_jacobian": None,
                "profile_derivative": None, "requires_2d_fallback": True}
    alpha_slopes = -mu[1:] / mu[0]
    reduced = j[:, 1:] + j[:, [0]] * alpha_slopes
    av, ab = reduced[a_row]
    cv, cb = reduced[c_row]
    det_schur = mu[0] * (av * cb - ab * cv)
    determinant = float(np.linalg.det(j[[mean_row, a_row, c_row]]))
    weak = abs(av) <= tolerance * max(1., np.linalg.norm(reduced[a_row]))
    return {"status": "weak_A_v_direction" if weak else "ok",
            "reduced_jacobian": reduced, "alpha_v": alpha_slopes[0], "alpha_b": alpha_slopes[1],
            "dv_db": None if weak else -ab / av,
            "profile_derivative": None if weak else cb - cv * ab / av,
            "determinant": determinant, "schur_determinant": float(det_schur),
            "determinant_identity_error": abs(determinant - det_schur),
            "requires_2d_fallback": weak, "global_monotonicity_claim": False}


def _absence_at_mean_root(n, root, m, Q):
    """O(Q**2) A integral, independent of the selected C implementation."""
    if m == 0:
        return 1.
    z, weights = _normal_rule(Q)
    effects = sqrt(root["v"]) * z
    y = expit(-root["alpha"] - effects[:, None] - effects[None, :]) @ weights
    B = m * (n - 2) - comb(m, 2)
    return float(exp(B * log1p(-root["b"] / comb(n - 1, 2))) * (weights @ y ** m))


def profile_ext3_exact_roots(observed_moments, public_config, *, population_callback=None,
                              deadline=None, max_population_calls=None):
    """Discover finite-box EXT3 roots by mean elimination and branch scans.

    All v sign changes and sampled local |F_A| minima are searched at every
    requested b. Discovered branches are matched by nearest-v continuation;
    C crossings and derivative sign changes are refined. A bounded 2D search
    supplies a separate fallback when roots/branches are absent or singular.
    Finite grids, branch matching, and local fallback do not certify that all
    mathematical roots have been found. ``deadline`` is absolute monotonic
    time, enabling a caller to share its total pipeline budget.

    A callback has the population_selected_moments signature and can share a
    caller's complete-evaluation budget. The cheap independent A integral is
    still used. Artificial model tests explicitly enable the public test
    setting ``profile_use_population_absence`` to replace that A integral.
    """
    config = dict(public_config)
    if isinstance(observed_moments, dict):
        n = observed_moments.get("n", config.get("n"))
        if "values" in observed_moments:
            observed = np.asarray(observed_moments["values"], dtype=float)
        else:
            observed = np.array([observed_moments[key] for key in ("mu", "A10", "C10")], dtype=float)
    else:
        n, observed = config.get("n"), np.asarray(observed_moments, dtype=float)
    n = _n(n)
    if observed.shape != (3,) or not np.all(np.isfinite(observed)):
        raise ValueError("EXT3 requires finite observed (mu,A10,C10)")
    lo, hi = public_parameter_bounds(n, config)
    Q = int(config.get("Q", config.get("quadrature_order", 64)))
    _normal_rule(Q)
    m = int(np.floor(.1 * (n - 1) + .5))
    scales = np.array([7., 1., 5.])
    tolerance = float(config.get("root_scaled_tolerance", config.get("root_tolerance", 1e-8)))
    parameter_tolerance = float(config.get("root_parameter_tolerance", 1e-6))
    budget = int(config.get("max_population_calls", 300) if max_population_calls is None else max_population_calls)
    if tolerance <= 0 or parameter_tolerance <= 0 or budget < 0:
        raise ValueError("profile tolerances/budget must be positive")
    started = time.monotonic()
    limit = started + float(config.get("time_limit", 30.))
    if deadline is not None:
        limit = min(limit, float(deadline))
    stats = {"population_calls": 0, "population_cache_hits": 0, "alpha_root_calls": 0,
             "absence_evaluations": 0, "absence_cache_hits": 0}
    diagnostics = {"scope": "finite_box_exact_moment_roots", "global_certified": False,
                   "all_roots_found_claim": False, "branch_matching": "nearest_v_continuation",
                   "grid_resolution_is_finite": True, "fallback_2d": [], "warnings": [],
                   "Q": Q, "background_requested_Q": Q, "background_effective_Q": min(512, 2 * Q),
                   "absence_requested_Q": Q,
                   "root_scaled_tolerance": tolerance, "budget_exhausted": False}
    result = {"status": None, "roots": [], "branches": [], "uniform_inverse": None,
              "feasibility": None, "diagnostics": diagnostics, "cost": stats,
              "global_certified": False}
    cache_slices = {}

    class BudgetExceeded(RuntimeError):
        pass

    def guard(population=False):
        if time.monotonic() >= limit or (population and stats["population_calls"] >= budget):
            diagnostics["budget_exhausted"] = True
            raise BudgetExceeded("shared profile budget exhausted")

    def finish(status):
        result["status"] = status
        stats["wall_seconds"] = time.monotonic() - started
        diagnostics["root_count"] = len(result["roots"])
        diagnostics["root_b_spread"] = (max(r["theta"][2] for r in result["roots"]) -
                                         min(r["theta"][2] for r in result["roots"])) if result["roots"] else None
        result["unassigned_slice_points"] = [row for rows in cache_slices.values()
                                              for row in rows if "branch_id" not in row]
        return result

    # A0 is constant and A1 exactly equals the projected mean complement.
    if m < 2:
        diagnostics["warnings"].append("A10 has no independent variance-identification direction at this n")
        return finish("rank_deficient_absence_mark")
    feasibility = absence_feasibility_bounds(n, float(observed[0]), {m: float(observed[1])})
    result["feasibility"] = feasibility
    if not feasibility["feasible_necessary"]:
        return finish("necessary_infeasible")
    if feasibility["status"] == "degenerate_mean":
        return finish("degenerate_mean")
    upper_b = min(hi[2], feasibility["b_upper"])
    if upper_b < lo[2]:
        return finish("necessary_infeasible")
    uniform = uniform_two_moment_inverse(n, float(observed[0]), float(observed[1]), m, config)
    result["uniform_inverse"] = uniform
    cache_mean, cache_a, cache_pop = {}, {}, {}
    if population_callback is None:
        from .stage4_s2_population import population_selected_moments
        population = population_selected_moments
    else:
        population = population_callback

    def mean_root(v, b):
        guard()
        key = (float(v), float(b))
        if key not in cache_mean:
            stats["alpha_root_calls"] += 1
            cache_mean[key] = solve_alpha_given_projected_mean(n, float(observed[0]), *key,
                                                               config, quadrature_order=Q)
        return cache_mean[key]

    def pop(root):
        guard()
        key = (float(root["c"]), float(root["v"]), float(root["b"]))
        if key in cache_pop:
            stats["population_cache_hits"] += 1
            return cache_pop[key]
        guard(population=True)
        stats["population_calls"] += 1
        val = population(n, np.asarray(key), "EXT3-C10", Q=Q, jacobian=True)
        values, jac = np.asarray(val["values"], dtype=float), np.asarray(val["jacobian"], dtype=float)
        if values.shape != (3,) or jac.shape != (3, 3) or not np.all(np.isfinite(values)) or not np.all(np.isfinite(jac)):
            raise ArithmeticError("population callback returned invalid EXT3 values/J")
        cache_pop[key] = (values, jac)
        return values, jac

    def fa(v, b):
        guard()
        key = (float(v), float(b))
        if key in cache_a:
            stats["absence_cache_hits"] += 1
            return cache_a[key]
        root = mean_root(*key)
        if not root["finite_root"]:
            cache_a[key] = np.nan
        else:
            stats["absence_evaluations"] += 1
            a = (pop(root)[0][1] if config.get("profile_use_population_absence", False)
                 else _absence_at_mean_root(n, root, m, Q))
            cache_a[key] = float(a - observed[1])
        return cache_a[key]

    def state(v, b, source):
        root = mean_root(v, b)
        if not root["finite_root"]:
            return None
        values, jac = pop(root)
        elimination = eliminated_jacobian(jac, tolerance=float(config.get("profile_derivative_tolerance", 1e-10)))
        return {"theta": root["theta"], "alpha": root["alpha"], "v": float(v), "b": float(b),
                "values": values, "residual": values - observed,
                "scaled_residual": (values - observed) / scales,
                "A_residual": float(values[1] - observed[1]), "C_residual": float(values[2] - observed[2]),
                "profile_derivative": elimination["profile_derivative"],
                "requires_2d_fallback": elimination["requires_2d_fallback"], "source": source}

    def register(candidate):
        if candidate is None or np.max(np.abs(candidate["scaled_residual"])) > tolerance:
            return
        for old in result["roots"]:
            if np.max(np.abs(old["theta"] - candidate["theta"])) <= parameter_tolerance:
                old.setdefault("additional_sources", []).append(candidate["source"])
                return
        result["roots"].append(candidate)

    vgrid = np.asarray(config.get("profile_v_grid", np.linspace(lo[1], hi[1], 25)), dtype=float)
    bgrid = np.asarray(config.get("profile_b_grid", np.linspace(lo[2], upper_b, 17)), dtype=float)
    if vgrid.ndim != 1 or bgrid.ndim != 1 or not np.all(np.isfinite(vgrid)) or not np.all(np.isfinite(bgrid)):
        raise ValueError("profile grids must be finite one-dimensional arrays")
    vgrid = np.unique(np.r_[lo[1], vgrid[(vgrid >= lo[1]) & (vgrid <= hi[1])], hi[1]])
    bgrid = np.unique(np.r_[lo[2], bgrid[(bgrid >= lo[2]) & (bgrid <= upper_b)], upper_b,
                            [uniform["b"]] if uniform["finite_root"] else []])
    diagnostics.update(b_grid=bgrid, v_grid=vgrid, effective_b_upper=float(upper_b))

    def slice_roots(b):
        guard()
        b = float(b)
        if b in cache_slices:
            return cache_slices[b]
        found = []

        def add(v, source):
            if not lo[1] <= v <= hi[1] or not isfinite(fa(v, b)) or abs(fa(v, b)) > tolerance:
                return
            if not any(abs(v - old[0]) <= parameter_tolerance for old in found):
                found.append((float(v), source))

        fs = np.array([fa(v, b) for v in vgrid])
        for v, f in zip(vgrid, fs):
            if isfinite(f) and abs(f) <= tolerance:
                add(v, "v_grid_or_boundary")
        for i in range(len(vgrid) - 1):
            if np.isfinite(fs[i:i + 2]).all() and fs[i] * fs[i + 1] < 0:
                try:
                    vr = brentq(lambda v: fa(v, b), vgrid[i], vgrid[i + 1], xtol=1e-11)
                    add(vr, "v_sign_change")
                except (ValueError, ArithmeticError):
                    diagnostics["warnings"].append("v_bracket_refinement_failed")
        # Even/touching roots need not change sign. Search all sampled local
        # |F_A| minima; success still requires the declared residual tolerance.
        for i in range(1, len(vgrid) - 1):
            if np.isfinite(fs[i - 1:i + 2]).all() and abs(fs[i]) <= min(abs(fs[i - 1]), abs(fs[i + 1])):
                def square(v):
                    f = fa(v, b)
                    return f * f if isfinite(f) else 1e6
                candidate = minimize_scalar(square, bounds=(vgrid[i - 1], vgrid[i + 1]),
                                             method="bounded", options={"xatol": 1e-11})
                add(candidate.x, "v_touching_minimum")
        rows = []
        cache_slices[b] = rows
        for v, source in sorted(found):
            row = state(v, b, source)
            if row is not None:
                rows.append(row)
                register(row)
        diagnostics["discovered_slice_count"] = len(cache_slices)
        return rows

    def continuation(b, left, right):
        rows = slice_roots(b)
        if not rows:
            raise ValueError("branch unavailable at intermediate b")
        fraction = (b - left["b"]) / (right["b"] - left["b"]) if right["b"] != left["b"] else .5
        anchor = left["v"] + fraction * (right["v"] - left["v"])
        return min(rows, key=lambda row: abs(row["v"] - anchor))

    try:
        branch_rows = []
        next_id = 0
        previous = []
        for b in bgrid:
            rows = slice_roots(b)
            unmatched = set(range(len(previous)))
            for row in rows:
                # This is finite numerical continuation, not a topology proof.
                if unmatched:
                    k = min(unmatched, key=lambda k: abs(previous[k]["v"] - row["v"]))
                    row["branch_id"] = previous[k]["branch_id"]
                    unmatched.remove(k)
                else:
                    row["branch_id"] = next_id
                    next_id += 1
                    result["branches"].append({"branch_id": row["branch_id"], "points": [],
                                               "certified_connected": False})
                branch_rows.append(row)
                result["branches"][row["branch_id"]]["points"].append(row)
                register(row)
            previous = rows
        for branch in result["branches"]:
            points = branch["points"]
            for left, right in zip(points[:-1], points[1:]):
                if left["C_residual"] * right["C_residual"] < 0:
                    try:
                        b = brentq(lambda b: continuation(b, left, right)["C_residual"],
                                   left["b"], right["b"], xtol=1e-10)
                        row = dict(continuation(b, left, right), source="C_sign_change")
                        register(row)
                    except (ValueError, ArithmeticError):
                        diagnostics["warnings"].append("C_branch_refinement_failed")
                dl, dr = left["profile_derivative"], right["profile_derivative"]
                if dl is not None and dr is not None and dl * dr < 0:
                    try:
                        def derivative(b):
                            d = continuation(b, left, right)["profile_derivative"]
                            if d is None:
                                raise ValueError("weak A_v on branch")
                            return d
                        b = brentq(derivative, left["b"], right["b"], xtol=1e-10)
                        row = dict(continuation(b, left, right), source="C_stationary_touch_candidate")
                        diagnostics.setdefault("C_stationary_candidates", []).append(row)
                        register(row)
                    except (ValueError, ArithmeticError):
                        diagnostics["warnings"].append("C_derivative_refinement_failed")
            for i in range(1, len(points) - 1):
                left, middle, right = points[i - 1:i + 2]
                if abs(middle["C_residual"]) <= min(abs(left["C_residual"]), abs(right["C_residual"])):
                    def square(b):
                        try:
                            f = continuation(b, left, right)["C_residual"]
                            return f * f
                        except ValueError:
                            return 1e6
                    candidate = minimize_scalar(square, bounds=(left["b"], right["b"]), method="bounded",
                                                 options={"xatol": 1e-10, "maxiter": 80})
                    try:
                        register(dict(continuation(candidate.x, left, right), source="C_touching_minimum"))
                    except ValueError:
                        pass
        need_fallback = (not result["roots"] or any(row["requires_2d_fallback"] for row in branch_rows))
        if need_fallback and bool(config.get("profile_2d_fallback", True)):
            diagnostics["fallback_reason"] = "no_discovered_root_or_weak_A_v"
            starts = [(r["v"], r["b"]) for r in sorted(branch_rows, key=lambda r: np.linalg.norm(r["scaled_residual"]))]
            if not starts:
                legal = [(abs(a), v, b) for (v, b), a in cache_a.items() if isfinite(a)]
                starts = [(v, b) for _, v, b in sorted(legal)]
            selected_starts = []
            for start in starts:
                if not any(np.linalg.norm(np.subtract(start, old)) <= parameter_tolerance for old in selected_starts):
                    selected_starts.append(start)
                if len(selected_starts) >= int(config.get("profile_2d_starts", 4)):
                    break
            for start in selected_starts:
                def residual(vb):
                    row = state(float(vb[0]), float(vb[1]), "2d_fallback")
                    return row["scaled_residual"][[1, 2]] if row is not None else np.full(2, 1e3)
                # Independent numerical finite differences are intentional here;
                # the principal nonlinear solver uses its own analytic TRF J.
                if upper_b == lo[2]:
                    diagnostics["fallback_2d"].append({"status": "zero_width_b_domain"})
                    break
                fit = least_squares(residual, start, bounds=([lo[1], lo[2]], [hi[1], upper_b]),
                                    xtol=1e-11, ftol=1e-11, gtol=1e-11,
                                    max_nfev=int(config.get("profile_2d_max_nfev", 60)))
                row = state(float(fit.x[0]), float(fit.x[1]), "2d_fallback")
                diagnostics["fallback_2d"].append({"start": start, "success": bool(fit.success),
                                                  "nfev": int(fit.nfev), "cost": float(fit.cost),
                                                  "candidate": row, "global_certified": False})
                register(row)
    except (BudgetExceeded, TimeoutError) as exc:
        diagnostics["budget_exhausted"] = True
        diagnostics["budget_stop_reason"] = str(exc)
        return finish("budget_exhausted")
    result["roots"].sort(key=lambda row: tuple(row["theta"]))
    return finish("roots_found" if result["roots"] else "no_roots_discovered")
