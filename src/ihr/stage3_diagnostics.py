"""D0 diagnostics for the unchanged historical composite objective.

These functions diagnose an objective, not full-graph evidence or a posterior.
In particular, a negative one-sided score is not a global optimality proof.
The profile fits only G; truth belongs in explicitly labelled runner diagnostics.
"""
from __future__ import annotations

import math
import time

import numpy as np
from threadpoolctl import threadpool_limits

from .composite_likelihood import (
    CompositeResourceLimit, _Problem, _configuration, _log1mexp, _raw_edge,
    _raw_triad, _summary,
)
from .data import Graph, validate_rho


DEFAULT_PROFILE_GRID = (0., .25, .5, 1., 1.5, 2., 3., 4.)


def _graph(graph):
    if not isinstance(graph, Graph):
        raise TypeError("A Graph without latent truth is required")
    if graph.n < 3:
        raise ValueError("Composite diagnostics require n >= 3")


def _background_logs(graph, rho, pair_logits=None):
    """Retain finite-logit survival probabilities even if expit rounds to one."""
    probabilities = validate_rho(graph.n, rho)
    pairs = tuple(probabilities)
    if pair_logits is not None:
        eta = np.asarray(pair_logits, dtype=float)
        if eta.ndim == 0:
            eta = np.full(len(pairs), float(eta))
        if eta.shape != (len(pairs),) or not np.isfinite(eta).all():
            raise ValueError("pair_logits must be finite and follow all_pairs(n)")
        return -np.logaddexp(0., -eta), -np.logaddexp(0., eta)
    values = np.asarray([probabilities[pair] for pair in pairs])
    with np.errstate(divide="ignore"):
        return np.log(values), np.log1p(-values)


def _strength(graph, kappa3):
    if isinstance(kappa3, bool):
        raise ValueError("kappa3 must be a legal numeric strength")
    value = float(kappa3)
    exposure = math.comb(graph.n - 1, 2)
    if not math.isfinite(value) or not 0 <= value <= exposure:
        raise ValueError("kappa3 must lie in [0, C(n-1,2)]")
    return value / exposure


def _penalty(graph, u, lambda_u):
    weight = float(lambda_u)
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("lambda_u must be finite and nonnegative")
    if u is None:
        return 0.
    effects = np.asarray(u, dtype=float)
    if effects.shape != (graph.n,) or not np.isfinite(effects).all():
        raise ValueError("u must contain n finite actual node effects")
    return weight * float(effects @ effects) / 2


def _decomposition(s, lr, lq, pi, penalty, omega):
    le = float(_raw_edge(s, lr, lq, pi))
    lt = float(_raw_triad(s, lr, lq, pi))
    # The expression below is independent of subtracting LT-(n-2)LE.
    # log(1-pi/m) = log(1-pi)+log(r)-log(m), evaluated only on present edges.
    terms = None
    if pi < 1:
        l1pi = math.log1p(-pi)
        logr = np.asarray(_log1mexp(lq + (s.n - 3) * l1pi))
        logm = np.asarray(_log1mexp(lq + (s.n - 2) * l1pi))
        with np.errstate(invalid="ignore", divide="ignore"):
            edge_logs = l1pi + logr[s.observed] - logm[s.observed]
            sums = logr[s.triangle_pairs].sum(axis=1)
            triangle_logs = np.logaddexp(0., (-math.inf if pi == 0 else math.log(pi)) - l1pi - sums)
        # At pi=0, a possible observation has dependence exactly zero,
        # including legal backgrounds with zero-probability unused pairs.
        if pi == 0 and math.isfinite(le):
            edge_logs = np.zeros(s.observed_pairs)
            triangle_logs = np.zeros(s.triangle_count)
        terms = {
            "absence": -2 * s.total_triads * l1pi,
            "present_edges": (s.n - 2) * float(edge_logs.sum()),
            "triangles": float(triangle_logs.sum()),
        }
        independent = float(sum(terms.values()))
    else:
        independent = 0. if s.observed_pairs == s.total_pairs else math.nan
    finite = math.isfinite(le) and math.isfinite(lt) and math.isfinite(independent)
    subtraction = lt - (s.n - 2) * le if math.isfinite(lt) and math.isfinite(le) else None
    scaled = independent / (s.n - 2) if math.isfinite(independent) else None
    # Avoid 0*(-inf) at legal zero-weight endpoints.
    original = ((1 - omega) * le if omega != 1 else 0.) + (omega * lt / (s.n - 2) if omega else 0.) - penalty
    rewritten = le + omega * scaled - penalty if scaled is not None and math.isfinite(le) else None
    return {
        "status": "ok" if finite else "zero_probability_observation",
        "L_E": le, "L_T": lt,
        "L_dep": independent if math.isfinite(independent) else None,
        "L_dep_subtraction": subtraction, "L_dep_scaled": scaled,
        "regularization": penalty, "objective": original,
        "objective_rewritten": rewritten,
        "identity_absolute_error": abs(subtraction - independent) if finite else None,
        "objective_identity_absolute_error": abs(original - rewritten) if finite else None,
        "equation5_terms": terms,
        "equation5_domain_valid": finite,
        "n": s.n, "observed_pairs": s.observed_pairs,
        "triangles": s.triangle_count, "all_triads": s.total_triads,
        "pi": pi, "omega": omega,
        "objective_is_full_graph_evidence": False,
    }


def composite_decomposition(graph, rho, kappa3, *, u=None, lambda_u=1.,
                            omega=1., pair_logits=None):
    """Return Eqs. (3)/(5), with the old objective and independent log dependence.

    ``u`` means actual (centered, when matching the old degree model) effects,
    rather than its redundant raw optimizer coordinates. ``pair_logits`` is
    optional authoritative finite-logit numerical input in all_pairs order.
    Exact probability endpoints are accepted; impossible observations have
    explicit status and undefined dependence, without probability clipping.
    """
    _graph(graph)
    weight = float(omega)
    if not math.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("The historical omega domain is [0,1]")
    lr, lq = _background_logs(graph, rho, pair_logits)
    s = _summary(graph, uniform=False)
    return _decomposition(s, lr, lq, _strength(graph, kappa3),
                          _penalty(graph, u, lambda_u), weight)


def zero_score_diagnostics(graph, rho, *, u=None, lambda_u=1., omega=1.,
                           finite_difference_steps=(1e-4, 1e-5, 1e-6),
                           pair_logits=None):
    """Compare Eq. (4), the original analytic gradient, and one-sided FD.

    Background is held fixed. This is a profile derivative only under suitable
    envelope conditions, and even a negative derivative is only local evidence.
    The two-sided difference is deliberately never evaluated at illegal b<0.
    """
    _graph(graph)
    weight = float(omega)
    if not math.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("The historical omega domain is [0,1]")
    lr, lq = _background_logs(graph, rho, pair_logits)
    s = _summary(graph, uniform=False)
    penalty = _penalty(graph, u, lambda_u)
    if not (np.isfinite(lr).all() and np.isfinite(lq).all() and np.all(lr < 0) and np.all(lq < 0)):
        return {"status": "not_applicable_probability_boundary",
                "reason": "Eq. (4) comparison requires strictly interior background probabilities",
                "background_held_fixed": True, "global_optimum_certified": False}
    exposure = math.comb(graph.n - 1, 2)
    with np.errstate(over="ignore", invalid="ignore"):
        observed_inverse_sum = float(np.exp(-lr[s.observed]).sum())
        triangle_inverse_sum = float(np.exp(-lr[s.triangle_pairs].sum(axis=1)).sum())
        se = (graph.n - 2) / exposure * (observed_inverse_sum - s.total_pairs)
        sum_d = 2 * s.total_triads - (graph.n - 2) * observed_inverse_sum + triangle_inverse_sum
        sd = sum_d / ((graph.n - 2) * exposure)
    le, _, ge_pi = _raw_edge(s, lr, lq, 0., True)
    lt, _, gt_pi = _raw_triad(s, lr, lq, 0., True)
    old_edge = ge_pi / exposure
    old_triad_scaled = gt_pi / ((graph.n - 2) * exposure)
    old_dep = old_triad_scaled - old_edge
    analytic = {"S_E": se, "S_D": sd, "total": se + weight * sd,
                "raw_sum_D": sum_d, "regularization": 0.}
    old = {"S_E": old_edge, "S_D": old_dep,
           "total": (1 - weight) * old_edge + weight * old_triad_scaled,
           "L_T_scaled": old_triad_scaled, "regularization": 0.}
    errors = {key: abs(analytic[key] - old[key]) for key in ("S_E", "S_D", "total")}
    base = _decomposition(s, lr, lq, 0., penalty, weight)
    fd = []
    for raw_step in finite_difference_steps:
        step = float(raw_step)
        if not math.isfinite(step) or not 0 < 2 * step < exposure:
            raise ValueError("FD step must be positive and 2*step < C(n-1,2)")
        first = _decomposition(s, lr, lq, step / exposure, penalty, weight)
        second = _decomposition(s, lr, lq, 2 * step / exposure, penalty, weight)
        derivatives = {}
        for label, field in (("S_E", "L_E"), ("S_D", "L_dep_scaled"), ("total", "objective")):
            d1 = (first[field] - base[field]) / step
            d2 = (-3 * base[field] + 4 * first[field] - second[field]) / (2 * step)
            derivatives[label] = {"first_order": d1, "second_order": d2,
                                  "absolute_error": abs(d2 - analytic[label]),
                                  "scaled_absolute_error": abs(d2 - analytic[label]) / max(1., abs(analytic[label]))}
        fd.append({"step_kappa3": step, "derivatives": derivatives})
    finite = all(math.isfinite(x) for x in (*analytic.values(), *old.values(), *errors.values()))
    return {"status": "ok" if finite else "numeric_warning",
            "analytic": analytic, "old_analytic": old,
            "analytic_absolute_errors": errors, "finite_differences": fd,
            "at_zero": base, "background_held_fixed": True,
            "penalty_does_not_depend_on_kappa3": True,
            "global_optimum_certified": False,
            "profile_envelope_conditions_verified": False,
            "local_gamma_threshold": -se / sd if sd > 0 and math.isfinite(se / sd) else None}


def _theta_decomposition(problem, theta, kappa3):
    eta = np.asarray(problem.logits(theta))
    if eta.ndim == 0:
        eta = np.full(math.comb(problem.graph.n, 2), float(eta))
    lr, lq = -np.logaddexp(0., -eta), -np.logaddexp(0., eta)
    s = problem.s if not problem.uniform else _summary(problem.graph, uniform=False)
    return _decomposition(s, lr, lq, kappa3 / problem.exposure,
                          problem.penalty(theta), problem.omega)


def _projected_gradient(theta, gradient, parameter_bound):
    lower = np.r_[-30., np.full(len(theta) - 1, -parameter_bound)]
    upper = -lower
    result = np.asarray(gradient).copy()
    result[(theta <= lower + 1e-8) & (result < 0)] = 0.
    result[(theta >= upper - 1e-8) & (result > 0)] = 0.
    return result


def profile_composite(graph, public_config, rng):
    """Refit the old penalized background at every fixed strength, all starts.

    Config: historical CL options plus profile_grid, profile_starts (>=3),
    profile_point_time_limit and optional total profile_time_limit. The default
    lambda=1 and [-30,30]/[-20,20] boxes exactly match the historical model.
    A best-found value is selected from *all* returned starts, with warnings
    retained. Missing starts/points remain explicit planned records.
    """
    _graph(graph)
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a recorded numpy Generator stream")
    config = dict(public_config or {})
    forbidden = {"truth", "H", "rho_true", "pi_true", "true_tau", "true_u",
                 "true_kappa3", "true_hyperedges", "oracle_parameters", "true_dyads"}
    if forbidden & set(config):
        raise ValueError("Latent truth cannot enter the graph-only profile")
    config.setdefault("model", "degree")
    config.setdefault("lambda_u", 1.)
    config.setdefault("max_kappa3", 4.)
    config.setdefault("max_iterations", 300)
    c = _configuration(config)
    omega = float(c.get("omega", 1.))
    if not math.isfinite(omega) or not 0 <= omega <= 1:
        raise ValueError("The original omega legal domain is [0,1]")
    # A full summary is necessary even when omega=0 is explicitly diagnosed.
    if omega == 0:
        raise ValueError("Use omega>0 so profile diagnostics retain all triad patterns")
    grid = tuple(float(x) for x in c.get("profile_grid", DEFAULT_PROFILE_GRID))
    if not grid or len(set(grid)) != len(grid):
        raise ValueError("profile_grid must contain distinct legal strengths")
    for value in grid:
        _strength(graph, value)
        if value >= math.comb(graph.n - 1, 2):
            raise ValueError("The finite-logit legacy profile requires pi < 1")
    starts = int(c.get("profile_starts", 3))
    if starts < 3:
        raise ValueError("At least three background starts per fixed strength are required")
    point_budget = float(c.get("profile_point_time_limit", c["time_limit"]))
    total_budget = float(c.get("profile_time_limit", point_budget * len(grid)))
    if not all(math.isfinite(t) and t > 0 for t in (point_budget, total_budget)):
        raise ValueError("Profile wall budgets must be positive finite seconds")
    started = time.perf_counter()
    deadline = started + total_budget
    c["time_limit"] = total_budget
    problem = _Problem(graph, c, omega, known_pi=0.)
    c["effective_max_kappa3"] = min(c["max_kappa3"], problem.exposure * (1 - 1e-12))
    points = []
    with threadpool_limits(limits=1):
        for kappa in grid:
            problem.known_pi = kappa / problem.exposure
            point_deadline = min(deadline, time.perf_counter() + point_budget)
            plans = []
            for index in range(starts):
                seed = int(rng.integers(2**63 - 1))
                kind = "zero" if index == 0 else "degree_shrink"
                theta, details = problem.theta_start(kappa, kind)
                if index >= 2:
                    noise_rng = np.random.default_rng(seed)
                    theta[0] += float(noise_rng.normal(0, .5))
                    if len(theta) > 1:
                        noise = noise_rng.normal(0, .25, len(theta) - 1)
                        theta[1:] += noise - noise.mean()
                if problem.uniform and index == 1:
                    theta[0] += 1.
                plans.append((theta, seed, f"{kind}_start_{index}", details, index >= 2))
            records = []
            candidates = []
            for index, (theta, seed, kind, details, randomized) in enumerate(plans):
                if time.perf_counter() >= point_deadline:
                    records.append({"kind": kind, "seed": seed, "initial_theta": theta.tolist(),
                                    "status": "not_run_time_limit", "converged": False,
                                    "randomness_used": randomized})
                    continue
                fair_deadline = min(point_deadline, time.perf_counter() + (point_deadline - time.perf_counter()) / (starts - index))
                fitted, _, value, record = problem.optimize(theta, kappa, False, kind, seed, fair_deadline)
                record.update(details)
                record["randomness_used"] = randomized
                record["gradient"] = problem.value_gradient(fitted, False)[1].tolist()
                projected = _projected_gradient(fitted, np.asarray(record["gradient"]), float(c.get("parameter_bound", 20.)))
                record["projected_gradient_norm"] = float(np.linalg.norm(projected))
                record["projected_gradient_max_abs"] = float(np.max(np.abs(projected)))
                record["decomposition"] = _theta_decomposition(problem, fitted, kappa)
                records.append(record)
                if math.isfinite(value):
                    candidates.append((value, fitted, record, index))
            point = {"kappa3": kappa, "pi": kappa / problem.exposure,
                     "initializations": records, "initializations_planned": starts,
                     "initializations_attempted": sum("objective_value" in r for r in records),
                     "initializations_converged": sum(bool(r.get("converged")) for r in records)}
            if candidates:
                value, theta, selected, selected_index = max(candidates, key=lambda x: x[0])
                point.update(status=selected["status"], converged=selected["converged"],
                             objective=value, selected_initialization=selected_index,
                             selected_kind=selected["kind"], theta=theta.tolist(),
                             decomposition=selected["decomposition"],
                             initialization_objective_spread=max(x[0] for x in candidates) - min(x[0] for x in candidates),
                             gradient_norm=selected["gradient_norm"],
                             projected_gradient_norm=selected["projected_gradient_norm"])
                if kappa == 0:
                    eta = problem.logits(theta)
                    rho = float(1 / (1 + np.exp(-eta))) if problem.uniform else problem.engine.probabilities(theta)
                    u = None if problem.uniform else problem.engine.unpack(theta)[1]
                    point["zero_scores"] = zero_score_diagnostics(graph, rho, u=u,
                        lambda_u=c["lambda_u"], omega=omega, pair_logits=eta)
                    point["zero_scores"]["old_problem_gradient"] = float(problem.value_gradient(np.r_[theta, 0.], True)[1][-1])
                    point["zero_scores"]["old_problem_gradient_absolute_error"] = abs(point["zero_scores"]["old_problem_gradient"] - point["zero_scores"]["analytic"]["total"])
            else:
                point.update(status="not_run_time_limit", converged=False, objective=None)
            points.append(point)
    returned = [p for p in points if p["objective"] is not None]
    selected_point = max(returned, key=lambda x: x["objective"]) if returned else None
    return {"status": "ok" if all(p["converged"] for p in points) else "fit_warning",
            "method_id": "D0-LEGACY-CL-PROFILE", "information_regime": "graph_only",
            "oracle_access": False, "n": graph.n, "grid": list(grid), "points": points,
            "best_found_grid_kappa3": selected_point["kappa3"] if selected_point else None,
            "lambda_u": c["lambda_u"], "omega": omega, "model": c["model"],
            "parameter_bounds": {"intercept": [-30., 30.],
                                 "raw_u": [-float(c.get("parameter_bound", 20.)), float(c.get("parameter_bound", 20.))]},
            "global_optimum_certified": False,
            "profile_is_finite_parameter_domain": True,
            "profile_is_sampling_confidence_interval": False,
            "point_time_limit": point_budget, "profile_time_limit": total_budget,
            "runtime": time.perf_counter() - started}
