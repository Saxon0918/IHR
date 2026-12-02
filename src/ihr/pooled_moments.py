"""Finite-network moments for iid Logistic random effects and OR triples.

Population identities are exact; Gaussian quadrature and numerical optimization
are approximations. These shared estimates do not supply node-pair probabilities.
"""
from __future__ import annotations

from functools import lru_cache
import math
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.special import roots_hermitenorm, logsumexp
from threadpoolctl import threadpool_limits

from .data import Graph
from .stage3_types import SharedEstimate


class MomentDeadline(TimeoutError):
    pass


@lru_cache(maxsize=12)
def gaussian_quadrature(order=64):
    if isinstance(order, bool) or int(order) != order or not 2 <= order <= 512:
        raise ValueError("quadrature_order must be an integer in [2,512]")
    z, w = roots_hermitenorm(int(order))
    w = w / math.sqrt(2 * math.pi)
    z.setflags(write=False); w.setflags(write=False)
    return z, w


def network_moments(graph):
    if not isinstance(graph, Graph):
        raise TypeError("network_moments expects a Graph")
    adj = [set() for _ in range(graph.n)]
    for i, j in graph.edges:
        adj[i].add(j); adj[j].add(i)
    degrees = [len(a) for a in adj]
    M = len(graph.edges)
    W = sum(d * (d - 1) // 2 for d in degrees)
    T = sum(len(adj[i] & adj[j]) for i, j in graph.edges) // 3
    f3 = sum(d * (d - 1) * (d - 2) for d in degrees)
    values = np.array([2 * M, 2 * W, 3 * T, f3], dtype=float) / graph.n if graph.n else np.zeros(4)
    return {"M": M, "W": W, "T": T, "edge_count": M, "wedge_count": W,
            "triangle_count": T, "degrees": degrees, "mu": float(values[0]),
            "f2": float(values[1]), "t_star": float(values[2]), "f3": float(values[3]),
            "values": values.tolist(), "empty_node_set": graph.n == 0}


def _validate(n, alpha, tau, b):
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 3:
        raise ValueError("n must be an integer >=3")
    if math.isnan(float(alpha)) or not math.isfinite(float(tau)) or tau < 0:
        raise ValueError("alpha must not be NaN and tau must be finite nonnegative")
    if not math.isfinite(float(b)) or not 0 <= b <= math.comb(n - 1, 2):
        raise ValueError("kappa3 must lie in [0,binom(n-1,2)]")


def _power(q, k):
    return 1. if k == 0 else (0. if q == 0 else math.exp(k * math.log(q)))


def _distribution_moments(n, alpha, effects, weights, b, effect_derivative=None):
    """Shared kernel for Gaussian quadrature and independent discrete validation."""
    K = math.comb(n - 1, 2); pi = b / K; q = 1 - pi
    eta = alpha + effects[:, None] + effects[None, :]
    lp = -np.logaddexp(0., -eta)
    lmiss = -np.logaddexp(0., eta)
    p, missing = np.exp(lp), np.exp(lmiss)
    # Integrate missing probabilities directly, without subtracting a rounded h.
    log_hmiss = np.minimum(0., logsumexp(lmiss + np.log(weights)[None, :], axis=1))
    if alpha == -math.inf: log_hmiss = np.zeros_like(log_hmiss)
    hmiss = np.exp(log_hmiss)
    dP = p * missing
    dh = np.column_stack((dP @ weights, (dP * (effect_derivative[:, None] + effect_derivative[None, :])) @ weights)) if effect_derivative is not None else None

    def spoke(s):
        exponent = n - s - 1
        log_external = 0. if exponent == 0 else (-math.inf if q == 0 else exponent * math.log1p(-pi))
        r = -np.expm1(log_hmiss + log_external)
        if dh is None:
            return r, None
        dr = np.zeros((len(weights), 3)); dr[:, :2] = _power(q, exponent) * dh
        if exponent:
            dr[:, 2] = hmiss * exponent * _power(q, exponent - 1) / K
        return r, dr

    r1, d1 = spoke(1); r2, d2 = spoke(2)
    exponent = n - 3
    log_external = 0. if exponent == 0 else (-math.inf if q == 0 else exponent * math.log1p(-pi))
    R = -np.expm1(lmiss + log_external)
    sw = np.sqrt(weights[:, None] * weights[None, :])
    A = R * sw; A2 = A @ A
    triangle_product = float(np.sum(A2 * A))
    values = np.zeros(4)
    values[0] = (n - 1) * (weights @ r1)
    values[1] = (n - 1) * (n - 2) * (pi + q * (weights @ (r2 * r2)))
    values[2] = b + K * q * triangle_product
    if n >= 4:
        r3, d3 = spoke(3)
        poly = q**3 * r3**3 + 3 * pi * q*q * r3 + 3*pi*pi*q + pi**3
        values[3] = (n-1)*(n-2)*(n-3) * (weights @ poly)
    jac = None
    if dh is not None:
        jac = np.zeros((4, 3))
        jac[0] = (n - 1) * (weights @ d1)
        jac[1] = (n-1)*(n-2) * q * (weights @ (2*r2[:, None]*d2))
        jac[1, 2] += (n-1)*(n-2) * (1 - weights @ (r2*r2)) / K
        dR = [dP * _power(q, exponent),
              dP * (effect_derivative[:, None]+effect_derivative[None, :]) * _power(q, exponent),
              missing * exponent * _power(q, exponent - 1) / K if exponent else np.zeros_like(R)]
        jac[2] = [K*q*3*float(np.sum(A2 * d * sw)) for d in dR]
        jac[2, 2] += 1 - triangle_product
        if n >= 4:
            dr_poly = 3*q**3*r3*r3 + 3*pi*q*q
            dpi_poly = -3*q*q*r3**3 + 3*(q*q-2*pi*q)*r3 + 6*pi*q
            jac[3] = (n-1)*(n-2)*(n-3) * (weights @ (dr_poly[:, None]*d3))
            jac[3, 2] += (n-1)*(n-2)*(n-3) * (weights @ dpi_poly) / K
    return values, jac, float((n - 1) * np.sum(weights[:, None] * weights[None, :] * p))


def population_moments_discrete(n, alpha, effects, weights, kappa3):
    _validate(n, alpha, 0., kappa3)
    effects, weights = np.asarray(effects, float), np.asarray(weights, float)
    if effects.ndim != 1 or weights.shape != effects.shape or not len(weights) or not np.isfinite(effects).all() or not np.isfinite(weights).all() or np.any(weights <= 0) or not np.isclose(weights.sum(), 1., rtol=0, atol=1e-12):
        raise ValueError("Invalid discrete iid random-effect distribution")
    return _distribution_moments(n, float(alpha), effects, weights, kappa3)[0]


def population_moments(n, alpha, tau, kappa3, quadrature_order=64):
    _validate(n, alpha, tau, kappa3)
    z, w = gaussian_quadrature(quadrature_order)
    return _distribution_moments(n, float(alpha), tau*z, w, kappa3)[0]


def population_moments_jacobian(n, alpha, tau, kappa3, quadrature_order=64):
    """Return moments and derivatives with columns alpha, tau, kappa3."""
    _validate(n, alpha, tau, kappa3)
    z, w = gaussian_quadrature(quadrature_order)
    values, jac, _ = _distribution_moments(n, float(alpha), tau*z, w, kappa3, z)
    return values, jac


def expected_background_degree(n, alpha, tau, quadrature_order=64):
    _validate(n, alpha, tau, 0.)
    z, w = gaussian_quadrature(quadrature_order)
    return _distribution_moments(n, float(alpha), tau*z, w, 0.)[2]


def _asymptotic(graph, stats, config, started, projected):
    mu, f2, b = np.asarray(stats["values"][:3], float)
    if mu == 0:
        return SharedEstimate(graph.n, -math.inf, None, 0., 0., "MOM-ASYM-PROJECTED" if projected else "MOM-ASYM",
            diagnostics={"status":"boundary", "converged":True, "raw_moments":stats,
                "background_endpoint":"zero", "tau_identifiable":False, "constraint_projection":projected,
                "projection_changed":False, "information_regime":"graph_only", "wall_seconds":time.perf_counter()-started})
    a = mu - 2*b
    raw_v = (f2-mu*mu-2*b)/(a*a) if a > 0 else None
    feasible = a > 0 and raw_v is not None and raw_v >= 0
    raw = {"a_infty": float(a), "variance_weight": None if raw_v is None else float(raw_v), "b": float(b)}
    if not feasible and not projected:
        return SharedEstimate(graph.n, None, None, None, None, "MOM-ASYM", diagnostics={
            "status": "moment_infeasible", "converged": False, "raw_moments": stats,
            "raw_inverse": raw, "wall_seconds": time.perf_counter()-started,
            "information_regime": "graph_only", "constraint_projection": False})
    if projected:
        # Public deterministic constraint projection; it is not an unbiased inverse.
        b = min(float(b), max(0., float(mu)/2))
        a = max(0., float(mu)-2*b)
        v = max(0., float((f2-mu*mu-2*b)/(a*a))) if a > 0 else None
    else:
        v = raw_v
    tau = math.sqrt(math.log1p(v)) if v is not None else None
    alpha = math.log(a/(graph.n-1))-tau*tau if a > 0 and tau is not None else -math.inf
    degree = expected_background_degree(graph.n, alpha, tau or 0., int(config.get("quadrature_order", 64)))
    return SharedEstimate(graph.n, alpha, tau, float(b), degree, "MOM-ASYM-PROJECTED" if projected else "MOM-ASYM",
        diagnostics={"status": "projected" if projected and not feasible else "complete", "converged": feasible,
        "raw_moments": stats, "raw_inverse": raw, "estimated_a_infty": float(a),
        "constraint_projection": projected, "projection_changed": not feasible,
        "background_endpoint": "zero" if a == 0 else None, "tau_identifiable": a > 0,
        "information_regime": "graph_only", "wall_seconds": time.perf_counter()-started})


def fit_pooled_moments(graph, public_config=None, rng=None):
    started = time.perf_counter(); config = dict(public_config or {})
    if not isinstance(graph, Graph) or graph.n < 3:
        raise ValueError("fit_pooled_moments requires a Graph with n>=3")
    forbidden = {"truth", "true_rho", "rho_true", "true_pi", "pi_true", "true_b", "true_tau", "true_u", "oracle", "oracle_parameters", "oracle_data", "true_hyperedges", "true_communities"}
    if forbidden & set(config):
        raise ValueError("Truth/oracle values are forbidden in public moment settings")
    stats = network_moments(graph); observed = np.asarray(stats["values"], float)
    mode = config.get("mode", "MOM-RE3")
    if mode in {"MOM-ASYM", "MOM-ASYM-PROJECTED"}:
        return _asymptotic(graph, stats, config, started, mode.endswith("PROJECTED"))
    legacy_domain = mode == "MOM-RE3-LEGACYDOMAIN"
    if mode not in {"MOM-RE3", "MOM-RE4", "MOM-RE3-LEGACYDOMAIN"}:
        raise ValueError("Unsupported shared moment method")
    pilot = bool(config.get("pilot_compatibility", False)); method = mode + ("-PILOT" if pilot else "")
    count = 4 if mode == "MOM-RE4" else 3
    scales = np.asarray(config.get("moment_scales", [7., 70., 5., 1000.]), float)[:count]
    if scales.shape != (count,) or not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("Positive finite moment scales are required")
    n = graph.n; K = math.comb(n-1, 2)
    lower = np.asarray(config.get("lower_bounds", [-8., 0., 0.]), float).copy()
    upper = np.asarray(config.get("upper_bounds", [5., 2.5, 4.]), float).copy()
    if lower.shape != (3,) or upper.shape != (3,): raise ValueError("Bounds must have three coordinates")
    if "max_kappa3" in config: upper[2] = float(config["max_kappa3"])
    if "b_bounds" in config or legacy_domain:
        bounds_b = np.asarray(config.get("b_bounds", [K*1e-8,K*(1-1e-8)]),float)
        if bounds_b.shape != (2,): raise ValueError("b_bounds must contain two endpoints")
        lower[2],upper[2] = bounds_b
    upper[2] = min(upper[2], K)
    if not np.isfinite(lower).all() or not np.isfinite(upper).all() or np.any(lower >= upper) or lower[1] != 0 or lower[2] < 0 or (not legacy_domain and lower[2] != 0):
        raise ValueError("Bounds must include exact tau=0 and b=0 and have positive widths")
    order = 32 if pilot else int(config.get("quadrature_order", 64))
    audit_order = 64 if pilot else int(config.get("quadrature_audit_order", 128))
    gaussian_quadrature(order); gaussian_quadrature(audit_order)
    wall_budget = float(config.get("time_limit", 90.))
    deadline = started + wall_budget
    if not math.isfinite(wall_budget) or wall_budget <= 0:
        raise ValueError("Positive time_limit is required")
    base = {"raw_moments": stats, "moment_scales": scales.tolist(), "quadrature_order": order,
        "quadrature_audit_order": audit_order, "information_regime": "graph_only", "pilot_compatibility": pilot,
        "parameter_coordinates": ["c=alpha+log(n-1)", "tau", "b"],
        "parameter_bounds": {"lower": lower.tolist(), "upper": upper.tolist()},
        "exact_zero_background_compared":not pilot, "positive_probability_floor_used":False,
        "solver_jacobian":"2-point" if pilot else "analytic",
        "global_optimum_certified": False, "statistical_units_are_independent_networks": True}
    if not graph.edges and lower[2] == 0:
        return SharedEstimate(n, -math.inf, None, 0., 0., method, diagnostics={**base,
            "status": "boundary", "converged": True, "objective": 0., "initializations": [],
            "boundary": {"zero_background": True, "b_zero": True}, "tau_identifiable": False,
            "joint_stationarity":{"applicable":False,"reason":"exact zero residual certifies the objective minimum; tau remains unidentified","zero_objective_certificate":True},
            "background_endpoint": "zero", "weak_identification": True, "wall_seconds": time.perf_counter()-started})
    if len(graph.edges) == math.comb(n, 2):
        return SharedEstimate(n, None, None, None, None, method, diagnostics={**base,
            "status": "not_identifiable", "converged": False, "objective": None,
            "initializations": [], "boundary": {"saturated_observation": True},
            "joint_stationarity":{"applicable":False,"reason":"saturated observation does not identify shared parameters"},
            "weak_identification": True, "wall_seconds": time.perf_counter()-started})
    starts = config.get("initializations", [[1.5, .1, .1], [.5, 1., 1.], [-1., 1.5, .1], [-2., 2., 2.]])
    starts = [np.asarray(x, float) for x in starts]
    if any(x.shape != (3,) or not np.isfinite(x).all() for x in starts) or len(starts) < 4:
        raise ValueError("At least four finite (c,tau,b) initializations are required")
    records, solutions = [], []
    cache = {}

    def evaluate(x, zero_background=False):
        key = (tuple(map(float, x)), zero_background)
        if key not in cache:
            if time.perf_counter() >= deadline:
                raise MomentDeadline("Shared-moment wall budget exhausted")
            alpha = -math.inf if zero_background else float(x[0])-math.log(n-1)
            values, jac = population_moments_jacobian(n, alpha, float(x[1]), float(x[2]), order)
            cache[key] = (values, jac)
        return cache[key]

    def optimize(initial, fixed, label, *, endpoint=False, profile=False):
        x0 = np.clip(np.asarray(initial, float), lower, upper)
        for j, value in fixed.items(): x0[j] = value
        active = [j for j in range(3) if j not in fixed]
        record = {"kind": label, "initial_values": x0.tolist(), "fixed_coordinates": dict(fixed),
            "zero_background": endpoint, "profile_only": profile, "seed": None, "randomness_used": False}
        if time.perf_counter() >= deadline:
            record.update(status="not_run_time_limit", converged=False); records.append(record); return None
        last = {"x": x0.copy()}; clock = time.perf_counter()
        def unpack(z):
            x = x0.copy(); x[active] = z; return x
        def residual(z):
            x = unpack(z); values, jac = evaluate(x, endpoint)
            r = (values[:count]-observed[:count])/scales
            last.update(x=x.copy(), residual=r.copy(), jac=jac.copy(), values=values.copy())
            return r
        def derivative(z):
            _, jac = evaluate(unpack(z), endpoint)
            return jac[:count, active]/scales[:, None]
        try:
            fitted = least_squares(residual, x0[active], jac="2-point" if pilot else derivative,
                bounds=(lower[active], upper[active]), max_nfev=int(config.get("max_nfev", 150)),
                xtol=float(config.get("xtol", 1e-8 if pilot else 1e-9)), ftol=float(config.get("ftol", 1e-8 if pilot else 1e-9)), gtol=float(config.get("gtol", 1e-8 if pilot else 1e-9)))
            residual(fitted.x)
            record.update(status="ok" if fitted.success else "fit_warning", converged=bool(fitted.success),
                          reason=str(fitted.message), nfev=int(fitted.nfev), optimality=float(fitted.optimality))
        except Exception as exc:
            record.update(status="time_limit" if isinstance(exc, MomentDeadline) else "numeric_error", converged=False,
                          reason=f"{type(exc).__name__}: {exc}")
        record["wall_seconds"] = time.perf_counter()-clock
        if "residual" in last:
            x = last["x"]; objective = float(last["residual"] @ last["residual"])
            record.update(final_values=x.tolist(), objective=objective, least_squares_cost=objective/2, residuals=last["residual"].tolist(),
                population_moments=last["values"].tolist(), gradient=(2*(last["jac"][:count]/scales[:,None]).T@last["residual"]).tolist())
            solution = (objective, x.copy(), endpoint, record)
            if not profile: solutions.append(solution)
        else: solution = None
        records.append(record); return solution

    with threadpool_limits(limits=1):
        for i, initial in enumerate(starts): optimize(initial, {}, f"positive_start_{i}")
        if not pilot:
            initial = min(solutions, key=lambda v:v[0])[1] if solutions else starts[0]
            if lower[2] == 0: optimize(initial, {2:0.}, "fixed_b_zero")
            optimize(initial, {1:0.}, "fixed_tau_zero")
            if lower[2] == 0: optimize(initial, {1:0.,2:0.}, "fixed_uniform_null")
            optimize(initial, {0:lower[0],1:0.}, "exact_zero_background", endpoint=True)
        if not solutions:
            return SharedEstimate(n, None, None, None, None, method, diagnostics={**base,
                "status": "time_limit" if time.perf_counter() >= deadline else "numeric_error", "converged": False,
                "initializations": records, "wall_seconds": time.perf_counter()-started})
        best = min(solutions, key=lambda v:v[0]); objective, x, endpoint, selected = best
        profile_rows = []
        if not pilot:
            grid = config.get("profile_b_grid", [0., .25, .5, 1., 1.5, 2., 3., 4.])
            for b in grid:
                if not lower[2] <= b <= upper[2]:
                    profile_rows.append({"b": b, "status": "outside_declared_domain"}); continue
                fits = [optimize(initial, {2:float(b)}, f"profile_b_{b}_start_{j}", profile=True)
                        for j, initial in enumerate([x, starts[-1]])]
                usable = [v for v in fits if v is not None]
                if usable:
                    found = min(usable, key=lambda v:v[0])
                    # Every profiled point is also a feasible joint estimate;
                    # never discard a better point merely because b was fixed.
                    solutions.extend(usable)
                    profile_rows.append({"b":float(b), "objective":found[0], "values":found[1].tolist(),
                                         "status":found[3]["status"], "converged":found[3]["converged"]})
                else: profile_rows.append({"b":float(b), "status":"not_run_time_limit"})
        objective, x, endpoint, selected = min(solutions, key=lambda v:(v[0],v[3].get("profile_only",False)))
        profile_best_before_polish = selected.get("profile_only",False)
        polish_record = None
        if profile_best_before_polish:
            # Release b under the original remaining deadline, without losing
            # a better feasible profile point if polishing fails or worsens it.
            optimize(x, {}, "joint_polish_from_profile")
            polish_record = records[-1]
            objective, x, endpoint, selected = min(solutions, key=lambda v:(v[0],v[3].get("profile_only",False)))
        alpha = -math.inf if endpoint else float(x[0])-math.log(n-1)
        tau = None if endpoint else float(x[1])
        values, jac = population_moments_jacobian(n, alpha, tau or 0., float(x[2]), order)
        audit = population_moments(n, alpha, tau or 0., float(x[2]), audit_order)
        error = np.abs(values-audit)
        weighted_jac = jac[:count]/scales[:,None]
        coordinate = "c,tau,b"
        if not endpoint and x[1] == 0:
            step = float(config.get("variance_diagnostic_step",1e-5))
            weighted_jac[:,1] = (population_moments(n,alpha,math.sqrt(step),float(x[2]),order)[:count]-values[:count])/(step*scales)
            coordinate = "c,v=tau^2,b (one-sided at v=0)"
        residual_final=(values[:count]-observed[:count])/scales
        stationarity_jac=weighted_jac.copy()
        stationarity_x=x.copy();stationarity_lower=lower.copy();stationarity_upper=upper.copy()
        stationarity_coordinates=coordinate
        boundary_tolerance=float(config.get("stationarity_boundary_tolerance",1e-8))
        if not endpoint and x[1]<=boundary_tolerance:
            step=float(config.get("variance_diagnostic_step",1e-5))
            stationarity_jac[:,1]=(population_moments(n,alpha,math.sqrt(x[1]**2+step),float(x[2]),order)[:count]-values[:count])/(step*scales)
            stationarity_x[1]=x[1]**2;stationarity_upper[1]=upper[1]**2
            stationarity_coordinates="c,v=tau^2,b (one-sided near v=0)"
        full_gradient=2*stationarity_jac.T@residual_final
        projected_gradient=full_gradient.copy()
        for j in range(3):
            at_lower=stationarity_x[j]<=stationarity_lower[j]+boundary_tolerance
            at_upper=stationarity_x[j]>=stationarity_upper[j]-boundary_tolerance
            if (at_lower and full_gradient[j]>0) or (at_upper and full_gradient[j]<0):
                projected_gradient[j]=0.
        projected_norm=float(np.linalg.norm(projected_gradient,ord=np.inf))
        stationarity_tolerance=float(config.get("joint_stationarity_tolerance",1e-6))
        joint_converged=bool(not endpoint and np.isfinite(projected_gradient).all() and projected_norm<=stationarity_tolerance)
        stationarity={"applicable":not endpoint,"coordinates":stationarity_coordinates,
            "full_objective_gradient":full_gradient.tolist(),"projected_gradient":projected_gradient.tolist(),
            "projected_gradient_inf_norm":projected_norm,"tolerance":stationarity_tolerance,
            "passed":joint_converged,"optimizer_reported_success":selected.get("converged",False),
            "selected_point_was_profile_only":selected.get("profile_only",False),
            "reason":"zero-background endpoint needs a background-intensity one-sided check; finite-c gradient cannot certify it" if endpoint else "complete declared box-constraint first-order engineering check, not global certification"}
        singular = np.linalg.svd(weighted_jac, compute_uv=False)
        near = [v for v in solutions if v[0] <= objective+float(config.get("near_optimal_objective_tolerance",1e-6))]
        spread = max(v[1][2] for v in near)-min(v[1][2] for v in near)
        weak = endpoint or singular[-1] < float(config.get("identification_singular_tolerance",1e-6)) or spread > float(config.get("weak_b_spread",.25))
        quad = bool(np.max(error[:count]/scales) > float(config.get("quadrature_scaled_tolerance",1e-4)))
        status = "profile_best_not_joint_stationary" if selected.get("profile_only",False) and not joint_converged else "weakly_identified" if endpoint else "joint_stationarity_warning" if not joint_converged else "quadrature_warning" if quad else "weakly_identified" if weak else "ok"
        diagnostics = {**base, "status":status, "converged":joint_converged,
            "optimizer_converged":selected.get("converged",False),"joint_stationarity":stationarity,
            "profile_best_before_polish":profile_best_before_polish,"joint_polish_record":polish_record,
            "objective":objective, "least_squares_cost":objective/2, "objective_type":"sum_squared_scaled_moment_residuals",
            "residuals":((values[:count]-observed[:count])/scales).tolist(),
            "population_moments":values.tolist(), "held_out_f3_residual":float(values[3]-observed[3]),
            "quadrature_error":error.tolist(), "quadrature_scaled_error":(error[:count]/scales).tolist(),
            "quadrature_warning":quad, "initializations":records, "profile":profile_rows,
            "scaled_jacobian_singular_values":singular.tolist(), "jacobian_coordinates":coordinate,
            "jacobian_parameter_scales":[1.,1.,1.],
            "jacobian_scaling":"diag(1/moment_scales) @ J @ diag(unit_parameter_scales); coordinate-dependent diagnostic",
            "scaled_jacobian_condition_number":float(singular[0]/singular[-1]) if singular[-1]>0 else None,
            "near_optimal_b_spread":float(spread), "near_optimal_solutions":len(near), "weak_identification":bool(weak),
            "selected_initialization":selected["kind"], "effective_gradient":selected.get("gradient"),
            "boundary":{"b_zero":bool(x[2]==0), "tau_zero":tau==0, "zero_background":endpoint,
                "upper_b":bool(abs(x[2]-upper[2])<1e-7), "c_box":bool(not endpoint and min(abs(x[0]-lower[0]),abs(x[0]-upper[0]))<1e-7),
                "upper_tau":bool(not endpoint and abs(x[1]-upper[1])<1e-7)},
            "background_endpoint":"zero" if endpoint else None, "tau_identifiable":not endpoint,
            "wall_seconds":time.perf_counter()-started, "wall_budget_exhausted":time.perf_counter()>=deadline}
        return SharedEstimate(n,alpha,tau,float(x[2]),0. if endpoint else expected_background_degree(n,alpha,tau,order),method,diagnostics=diagnostics)
