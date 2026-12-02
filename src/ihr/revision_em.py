"""Small-component exact EM and matched Monte Carlo EM diagnostics.

The reference objective is the *observed* native evidence minus the same
logistic ridge penalty, plus an explicitly declared Beta log density.  This
module never reads a truth object.  Exact comparison is deliberately refused
when any candidate component exceeds the declared exponential budget.
"""
from __future__ import annotations

from dataclasses import asdict
from itertools import combinations
import math
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, xlogy, xlog1py

from .background import _LogisticModel, parameter_digest
from .candidates import enumerate_candidates
from .inference import posterior, full_log_score, InferenceTimeout
from .revision_types import ParameterEstimate


def _settings(graph, public_config, known_pi):
    cfg = dict(public_config or {})
    model = cfg.get("model", "uniform")
    if model not in ("uniform", "degree"):
        raise ValueError("PE11 supports uniform or degree backgrounds only")
    if graph.n < 3:
        raise ValueError("PE11 requires at least three nodes")
    for key in ("lambda_u", "lambda_k", "time_limit", "tolerance"):
        if key in cfg and (not np.isfinite(cfg[key]) or float(cfg[key]) < 0):
            raise ValueError(f"Invalid {key}")
    limit = int(cfg.get("component_limit", cfg.get("exact_limit", 16)))
    if not 0 <= limit <= 20:
        raise ValueError("Exact EM component_limit must be between 0 and 20")
    if int(cfg.get("outer_iterations", 30)) < 1:
        raise ValueError("outer_iterations must be positive")
    beta = tuple(map(float, cfg.get("pi_beta", (1.0, 1.0))))
    if len(beta) != 2 or not np.isfinite(beta).all() or min(beta) < 1:
        raise ValueError("Zero-support EM requires pi_beta shapes >=1; legacy positive-floor priors need a separate ID")
    opportunity = math.comb(graph.n - 1, 2)
    upper_kappa = float(cfg.get("kappa3_max", min(5.0, opportunity)))
    if not np.isfinite(upper_kappa) or not 0 < upper_kappa <= opportunity:
        raise ValueError("kappa3_max must lie in (0, C(n-1,2)]")
    upper = min(upper_kappa / opportunity, 1.0 - 1e-12)
    fixed = known_pi if known_pi is not None else cfg.get("fixed_pi")
    if fixed is not None and (not np.isfinite(fixed) or not 0 <= float(fixed) <= 1):
        raise ValueError("fixed/known pi must lie in [0,1]")
    learn = bool(cfg.get("learn_pi", fixed is None)) and fixed is None
    if not learn and fixed is None:
        fixed = float(cfg.get("initial_pi", cfg.get("kappa3_initial", .5) / opportunity))
    return cfg, model, limit, beta, upper, fixed, learn


def _preflight(graph, cfg, limit):
    index = enumerate_candidates(graph, max_order=3, max_candidates=int(cfg.get("max_candidates", 100000)))
    maximum = max(map(len, index.components), default=0)
    reason = "candidate_budget" if index.truncated else ("component_limit" if maximum > limit else None)
    return index, {"candidate_count": len(index.candidates), "max_component": maximum,
                   "component_limit": limit, "resource_reason": reason,
                   "estimated_largest_states": 2 ** maximum if maximum <= 30 else None}


def _initial_state(engine, cfg, upper, fixed, initial):
    initial = {} if initial is None else initial
    if isinstance(initial, ParameterEstimate):
        initial = {**initial.parameters, "pi": initial.pi}
    if not isinstance(initial, dict):
        initial = {"theta": initial}
    if "theta" in initial:
        theta = np.asarray(initial["theta"], dtype=float).copy()
    else:
        theta = np.zeros(engine.dimension)
        density = len(engine.graph.edges) / max(1, len(engine.pairs))
        # This bounded density is an initialization only, not a probability
        # truncation in the fitted model or a truth-based correction.
        density = min(1 - 1e-6, max(1e-6, density))
        theta[0] = float(initial.get("alpha", math.log(density / (1 - density))))
        if engine.degree and "u" in initial:
            theta[1:] = initial["u"]
    if theta.shape != (engine.dimension,) or not np.isfinite(theta).all():
        raise ValueError("Initial theta has the wrong shape or nonfinite values")
    alpha, u, _ = engine.unpack(theta)
    theta = np.r_[alpha, u] if engine.degree else np.array([alpha])
    if abs(theta[0]) > 30 or (engine.degree and np.any(np.abs(theta[1:]) > engine.parameter_bound)):
        raise ValueError("Initial theta is outside the declared logistic bounds")
    pi = float(fixed if fixed is not None else initial.get("pi", cfg.get("initial_pi", cfg.get("kappa3_initial", .5) / math.comb(engine.n - 1, 2))))
    if not np.isfinite(pi) or not 0 <= pi <= (1 if fixed is not None else upper):
        raise ValueError("Initial pi is outside the declared bounds")
    return theta, pi


def _log_prior(pi, beta, learn):
    if not learn:
        return 0.0
    return float(xlogy(beta[0] - 1, pi) + xlog1py(beta[1] - 1, -pi))


def _q_pi(pi, count, universe, beta, learn):
    if not learn:
        return 0.0
    return float(xlogy(count + beta[0] - 1, pi) + xlog1py(universe - count + beta[1] - 1, -pi))


def _exact_config(cfg, limit, remaining):
    return {"exact_limit": limit, "max_candidates": int(cfg.get("max_candidates", 100000)),
            "exact_memory_mb": float(cfg.get("exact_memory_mb", 512)), "time_limit": max(.001, remaining)}


def _run_em(graph, cfg, model, limit, beta, upper, learn, theta0, pi0, rng, mode):
    started = time.perf_counter()
    budget = float(cfg.get("time_limit", 60))
    engine = _LogisticModel(graph, model, cfg)
    theta, pi = theta0.copy(), float(pi0)
    trace, stable = [], 0
    status, reason = "fit_warning", "maximum_iterations"
    tolerance = float(cfg.get("tolerance", 1e-5))
    required = int(cfg.get("stable_iterations", 2))
    universe = math.comb(graph.n, 3)
    mstep_info = None
    for iteration in range(int(cfg.get("outer_iterations", 30)) + 1):
        remaining = budget - (time.perf_counter() - started)
        if remaining <= 0:
            reason = "time_limit"
            break
        rho = engine.probabilities(theta)
        exact_cfg = _exact_config(cfg, limit, remaining)
        try:
            reference = posterior(graph, rho, {3: pi}, 3, exact_cfg, rng)
            if reference.log_evidence is None or reference.diagnostics.get("candidate_space_restricted"):
                reason = "exact_reference_not_available"
                break
            estep = reference
            if mode == "mcem" and pi not in (0, 1):
                mc_cfg = {**exact_cfg, **cfg.get("mcem_inference", {})}
                mc_cfg.update(exact_limit=0, max_candidates=exact_cfg["max_candidates"])
                mc_cfg.setdefault("chains", 4); mc_cfg.setdefault("burn_in", 100); mc_cfg.setdefault("samples", 200)
                mc_cfg["time_limit"] = min(float(mc_cfg.get("time_limit", remaining)), remaining)
                estep = posterior(graph, rho, {3: pi}, 3, mc_cfg, rng)
        except (InferenceTimeout, ValueError, FloatingPointError) as exc:
            reason = f"inference_error:{type(exc).__name__}:{exc}"
            break
        observed = float(reference.log_evidence - engine.penalty(theta) + _log_prior(pi, beta, learn))
        if not np.isfinite(observed):
            reason = "nonfinite_observed_objective"
            break
        selection = {e for e in estep.feasible_edges if len(e) == 3}
        proxy = full_log_score(graph, selection, rho, {3: pi}, 3) - engine.penalty(theta) + _log_prior(pi, beta, learn)
        _, effects, _ = engine.unpack(theta)
        entry = {"iteration": iteration, "theta": theta.tolist(), "alpha": float(theta[0]),
                 "u_summary": {"mean": float(effects.mean()), "std": float(effects.std()),
                               "min": float(effects.min()), "max": float(effects.max())},
                 "pi": pi, "kappa3": pi * math.comb(graph.n - 1, 2),
                 "expected_triads": float(sum(estep.higher_prob.values())),
                 "mean_coverage": float(sum(estep.cover_prob.values()) / len(graph.edges)) if graph.edges else 0.,
                 "coverage_denominator": "observed_pairs",
                 "observed_log_evidence": float(reference.log_evidence), "observed_objective": observed,
                 "best_state_joint_proxy": float(proxy), "background_penalty": engine.penalty(theta),
                 "e_step_kind": estep.diagnostics["inference_kind"],
                 "sampling_quality": estep.diagnostics.get("sampling_quality"), "preceding_mstep": mstep_info}
        if trace:
            entry["observed_objective_change"] = observed - trace[-1]["observed_objective"]
            entry["observed_objective_nondecreasing"] = entry["observed_objective_change"] >= -1e-8
            if mode == "exact" and not entry["observed_objective_nondecreasing"]:
                trace.append(entry)
                reason = "exact_em_monotonicity_violation"
                break
            change = max(float(np.linalg.norm(theta - np.asarray(trace[-1]["theta"]))) / max(1., np.linalg.norm(theta)),
                         abs(pi - trace[-1]["pi"]))
            entry["parameter_change"] = change
            stable = stable + 1 if change <= tolerance else 0
        trace.append(entry)
        if stable >= required:
            status, reason = "ok", "engineering_parameter_stability"
            break
        if iteration == int(cfg.get("outer_iterations", 30)):
            break
        expected = np.asarray([estep.dyad_prob[a] for a in engine.pairs])
        count = float(sum(estep.higher_prob.values()))
        old_q = -engine.objective_gradient(theta, expected)[0] + _q_pi(pi, count, universe, beta, learn)
        updated, mstep_info = engine.fit(expected, theta)
        next_pi = pi
        if learn:
            numerator, denominator = count + beta[0] - 1, universe + sum(beta) - 2
            next_pi = min(upper, max(0., numerator / denominator)) if denominator > 0 else 0.
        new_q = -engine.objective_gradient(updated, expected)[0] + _q_pi(next_pi, count, universe, beta, learn)
        mstep_info.update(q_change_same_estep=float(new_q - old_q), expected_triads=count,
                          pi_update_full_universe=universe, pi_before=pi, pi_after=next_pi)
        if not np.isfinite(new_q) or new_q < old_q - 1e-8:
            reason = "mstep_did_not_improve_same_q"
            break
        theta, pi = updated, float(next_pi)
    if not trace:
        return ParameterEstimate(graph.n, "PE11-U" if model == "uniform" else "PE11-D", {}, None,
            diagnostics={"status": "numeric_error", "converged": False, "convergence_reason": reason,
                         "wall_seconds": time.perf_counter() - started, "trace": []})
    # Return the parameters at the last *evaluated* state, never an unmatched
    # final M-step which ran out of time before its evidence was computed.
    last = trace[-1]; theta = np.asarray(last["theta"]); pi = last["pi"]
    alpha, u, _ = engine.unpack(theta)
    mstep_failures = sum(not e["preceding_mstep"]["success"] for e in trace if e["preceding_mstep"])
    sampling_warnings = sum(e["sampling_quality"] == "engineering_warning" for e in trace)
    parameter_stable = status == "ok"
    if status == "ok" and mstep_failures:
        status, reason = "fit_warning", "parameter_stable_with_mstep_warnings"
    elif status == "ok" and sampling_warnings:
        status, reason = "sampling_warning", "parameter_stable_with_sampling_warnings"
    diagnostics = {"status": status, "converged": status == "ok", "convergence_reason": reason,
        "wall_seconds": time.perf_counter() - started, "mode": mode, "trace": trace,
        "objective_type": "observed_log_evidence_minus_logistic_ridge_plus_beta_log_density",
        "objective_scale": "raw_full_observed_evidence", "objective_value": last["observed_objective"],
        "parameter_uncertainty_integrated": False, "learn_pi": learn, "pi_beta": list(beta),
        "lambda_u": engine.lambda_u, "lambda_k": engine.lambda_k, "pi_bounds": [0., upper] if learn else [pi0, pi0],
        "pi_boundary_zero": pi == 0, "pi_at_upper_bound": bool(learn and np.isclose(pi, upper, rtol=0, atol=1e-12)),
        "initial_theta": theta0.tolist(), "initial_pi": pi0,
        "initial_parameter_digest": parameter_digest(engine.probabilities(theta0), {3: pi0}),
        "parameter_stability_reached": parameter_stable, "mstep_failures": mstep_failures,
        "sampling_warning_count": sampling_warnings,
        "initialization_rng": "deterministic_public_configuration", "initialization_seeds": [],
        "selection_rule": "last_evaluated_state_for_matched_trajectory", "global_optimum_certified": False}
    return ParameterEstimate(graph.n, ("PE11-U" if model == "uniform" else "PE11-D") + ("-MCEM-control" if mode == "mcem" else ""),
        engine.probabilities(theta), pi, parameters={"model": model, "theta": theta.tolist(), "alpha": alpha, "u": u.tolist()}, diagnostics=diagnostics)


def fit_exact_em(graph, public_config, rng, initial=None, known_pi=None):
    """Graph-only PE11; ``known_pi`` is an explicit separate information regime."""
    started = time.perf_counter()
    cfg, model, limit, beta, upper, fixed, learn = _settings(graph, public_config, known_pi)
    index, preflight = _preflight(graph, cfg, limit)
    regime = "known_pi_oracle" if known_pi is not None else "graph_only_public_fixed_pi" if not learn else "graph_only"
    if preflight["resource_reason"]:
        return ParameterEstimate(graph.n, "PE11-U" if model == "uniform" else "PE11-D", {}, None, regime,
            diagnostics={**preflight, "status": "resource_skipped", "converged": False,
                         "convergence_reason": preflight["resource_reason"], "wall_seconds": time.perf_counter() - started,
                         "objective_type": "not_evaluated", "objective_scale": "raw_full_observed_evidence"})
    engine = _LogisticModel(graph, model, cfg)
    theta, pi = _initial_state(engine, cfg, upper, fixed, initial)
    starts = [(theta, pi)]
    if initial is None and learn:
        for kappa in cfg.get("kappa3_initializations", (.1, .5, 1.5)):
            candidate = float(kappa) / math.comb(graph.n - 1, 2)
            if 0 < candidate <= upper and candidate != pi:
                starts.append((theta.copy(), candidate))
        if beta[0] == 1:
            starts.append((theta.copy(), 0.))
    fits = []
    unstarted = []
    for x, p in starts:
        remaining = float(cfg.get("time_limit", 60)) - (time.perf_counter() - started)
        if remaining <= 0:
            unstarted.append({"theta": x.tolist(), "pi": p, "status": "not_started_time_limit"})
            continue
        fits.append(_run_em(graph, {**cfg, "time_limit": remaining}, model, limit, beta, upper, learn, x, p, rng, "exact"))
    if not fits:
        return ParameterEstimate(graph.n, "PE11-U" if model == "uniform" else "PE11-D", {}, None, regime,
            diagnostics={"status": "resource_skipped", "converged": False, "convergence_reason": "time_limit_before_estep",
                         "wall_seconds": time.perf_counter() - started, "unstarted_initializations": unstarted})
    valid = [e for e in fits if e.pi is not None and np.isfinite(e.diagnostics.get("objective_value", np.nan))]
    if not valid:
        result = fits[0]
    else:
        result = max(valid, key=lambda e: e.diagnostics["objective_value"])
    result.information_regime = regime
    result.diagnostics.update(preflight)
    result.diagnostics.update(initializations=[{"theta": x.tolist(), "pi": p} for x, p in starts],
        initialization_results=[{"pi_initial": e.diagnostics.get("initial_pi"), "pi_final": e.pi,
            "status": e.diagnostics["status"], "reason": e.diagnostics["convergence_reason"],
            "objective_value": e.diagnostics.get("objective_value")} for e in fits],
        initialization_selection="best_found_exact_observed_objective_not_global_certificate",
        unstarted_initializations=unstarted, wall_seconds=time.perf_counter() - started)
    return result


def _serialized(estimate):
    value = asdict(estimate)
    if isinstance(estimate.rho, dict):
        value["rho"] = [{"pair": list(a), "probability": p} for a, p in sorted(estimate.rho.items())]
    return value


def _uniform_profile(graph, cfg, limit, beta, upper, fixed, learn):
    """Budgeted grid plus local evidence optimization: no global certificate."""
    started = time.perf_counter(); budget = float(cfg.get("profile_time_limit", 10.))
    engine = _LogisticModel(graph, "uniform", cfg); calls = 0; best = None
    opportunity = math.comb(graph.n - 1, 2)
    def objective(x):
        nonlocal calls, best
        if time.perf_counter() - started > budget:
            raise TimeoutError
        theta = np.array([x[0]]); pi = float(x[1] / opportunity) if learn else float(fixed)
        try:
            result = posterior(graph, engine.probabilities(theta), {3: pi}, 3, _exact_config(cfg, limit, budget), np.random.default_rng(0))
            val = result.log_evidence + _log_prior(pi, beta, learn)
        except (ValueError, InferenceTimeout):
            return 1e100
        calls += 1
        if val is None or not np.isfinite(val): return 1e100
        if best is None or val > best["objective_value"]:
            best = {"alpha": float(x[0]), "pi": pi, "kappa3": pi * opportunity, "objective_value": float(val)}
        return -float(val)
    alphas = cfg.get("profile_alphas", (-6., -3., 0.))
    kappas = cfg.get("profile_kappas", (0., .25, 1.)) if learn else (None,)
    optimized, timed_out = [], False
    try:
        for alpha in alphas:
            for kappa in kappas:
                if learn and not 0 <= kappa <= upper * opportunity: continue
                x = [alpha, kappa] if learn else [alpha]
                objective(x)
                fit = minimize(objective, x, method="L-BFGS-B", bounds=[(-30, 30)] + ([(0., upper * opportunity)] if learn else []), options={"maxiter": int(cfg.get("profile_maxiter", 30))})
                optimized.append({"initial": x, "success": bool(fit.success), "message": str(fit.message)})
    except TimeoutError:
        timed_out = True
    return {"status": "partial_time_limit" if timed_out else "completed", "best_found": best,
        "objective_evaluations": calls, "local_runs": optimized, "global_optimum_certified": False,
        "wall_seconds": time.perf_counter() - started}


def exact_em_compare(graph, public_config, rng, initial=None, known_pi=None):
    """Compare exact/MC E-steps from identical actual parameters and penalty."""
    cfg, model, limit, beta, upper, fixed, learn = _settings(graph, public_config, known_pi)
    _, preflight = _preflight(graph, cfg, limit)
    if preflight["resource_reason"]:
        return {"status": "resource_skipped", **preflight, "exact_estimate": None, "mcem_estimate": None}
    engine = _LogisticModel(graph, model, cfg)
    theta, pi = _initial_state(engine, cfg, upper, fixed, initial)
    seeds = [int(v) for v in rng.integers(0, 2**32, size=2, dtype=np.uint64)]
    exact = _run_em(graph, cfg, model, limit, beta, upper, learn, theta, pi, np.random.default_rng(seeds[0]), "exact")
    mc = _run_em(graph, cfg, model, limit, beta, upper, learn, theta, pi, np.random.default_rng(seeds[1]), "mcem")
    regime = "known_pi_oracle" if known_pi is not None else "graph_only" if learn else "graph_only_public_fixed_pi"
    exact.information_regime = mc.information_regime = regime
    comparison = {"status": "completed" if exact.pi is not None and mc.pi is not None else "numeric_error", **preflight,
        "same_initialization": exact.diagnostics.get("initial_parameter_digest") == mc.diagnostics.get("initial_parameter_digest"),
        "same_penalty": True, "penalty": {"lambda_u": engine.lambda_u, "pi_beta": list(beta)},
        "shared_initialization": {"theta": theta.tolist(), "pi": pi}, "algorithm_seeds": seeds,
        "exact_estimate": _serialized(exact), "mcem_estimate": _serialized(mc),
        "exact_observed_evidence_trace": [e["observed_objective"] for e in exact.diagnostics["trace"]],
        "mcem_observed_evidence_trace": [e["observed_objective"] for e in mc.diagnostics["trace"]],
        "mcem_control_note": "Exact evidence is evaluated for diagnostics only; MC E-step uses its declared finite samples; no monotonicity guarantee",
        "global_optimum_certified": False}
    if model == "uniform" and cfg.get("run_profile", True):
        comparison["uniform_profile"] = _uniform_profile(graph, cfg, limit, beta, upper, fixed, learn)
    return comparison
