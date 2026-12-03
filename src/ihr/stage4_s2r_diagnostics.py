"""Read-only, independent diagnostics for frozen S2 numerical outputs.

No fitting or simulation occurs here.  In particular, the residual at a valid
overidentified minimum is not labelled numerical optimization error.  Local
finite-difference Hessians are diagnostic estimates, never a convexity proof.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
import time

import numpy as np

from .data import Graph
from .io import content_hash, jsonable, sha256_file, write_json
from .stage4_s1_simulation import observed_statistics
from .stage4_s2_population import MOMENT_SETS, SCALES, population_selected_moments


S2_SOURCE = "06191bc53d66fcce2b90e73225bded773bae87d02393e0dd6ecaebdfd45f18f8"
S2_COMMIT = "fd0092c729a4bcbf7139e2ba618902ae90bda382"
METHODS = ("B0", "B1", "N1", "B3", "S2-ORACLE-W", "RE4-I", "RE4-ORACLE-W")
MODERN = METHODS[1:]
MOMENTS = {"B0": "RE3", "B1": "RE3", "N1": "EXT3-C10", "B3": "EXT5-C10",
           "S2-ORACLE-W": "EXT5-C10", "RE4-I": "RE4", "RE4-ORACLE-W": "RE4"}


def read_frozen(path, expected=None):
    path = Path(path)
    if expected is not None and sha256_file(path) != expected:
        raise ValueError(f"Frozen artifact hash mismatch: {path}")
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as stream:
        return json.load(stream)


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, sorted({k for row in rows for k in row}), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(jsonable(v), sort_keys=True) if isinstance(v, (list, dict, tuple, np.ndarray))
                             else v for k, v in jsonable(row).items()})


def independent_kkt(theta, gradient, lower, upper, fixed=()):
    """Direct Euclidean mapping; no call to either production KKT implementation."""
    theta, gradient = np.asarray(theta, float), np.asarray(gradient, float)
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    effective = gradient.copy()
    effective[list(fixed)] = 0.
    mapping = theta - np.minimum(np.maximum(theta - effective, lower), upper)
    norm = float(np.max(np.abs(mapping)))
    feasible = bool(np.all(theta >= lower) and np.all(theta <= upper))
    return {"mapping": mapping, "norm_inf": norm, "passed": bool(feasible and norm <= 1e-6),
            "feasible": feasible, "active_lower": theta <= lower + 1e-8,
            "active_upper": theta >= upper - 1e-8}


def spectrum(matrix, rcond=1e-10):
    matrix = np.asarray(matrix, float)
    if matrix.shape[1] == 0:
        return {"singular_values": [], "rank": 0, "columns": 0, "full_column_rank": True,
                "condition": None, "condition_is_infinite": False}
    singular = np.linalg.svd(matrix, compute_uv=False)
    rank = int(np.sum(singular > singular[0] * rcond)) if singular[0] else 0
    full = rank == matrix.shape[1]
    return {"singular_values": singular, "rank": rank, "columns": matrix.shape[1],
            "full_column_rank": full, "condition": float(singular[0] / singular[-1]) if full else None,
            "condition_is_infinite": not full}


def schur_diagnostic(hessian, gradient, interior):
    """Stable block solve; no division by a weak or nonpositive curvature."""
    H, g = np.asarray(hessian, float), np.asarray(gradient, float)
    if not interior:
        return {"status": "not_applicable_boundary", "certified_parameter_error": False}
    A = H[:2, :2]
    eigen = np.linalg.eigvalsh(A)
    floor = 1e-10 * max(1., float(np.linalg.norm(H, 2)))
    if eigen[0] <= floor:
        return {"status": "weak_or_nonpositive_nuisance", "nuisance_eigenvalues": eigen,
                "certified_parameter_error": False}
    # Solve the two right hand sides together; never form an inverse.
    solved = np.linalg.solve(A, np.column_stack((H[:2, 2], g[:2])))
    curvature = float(H[2, 2] - H[2, :2] @ solved[:, 0])
    adjusted = float(g[2] - H[2, :2] @ solved[:, 1])
    return {"status": "ok_local_diagnostic" if curvature > floor else "weak_or_nonpositive_schur",
            "schur_curvature": curvature, "adjusted_gradient": adjusted,
            "suggested_db": -adjusted / curvature if curvature > floor else None,
            "curvature_floor": floor, "certified_parameter_error": False}


def _selected_candidate(fit):
    theta = fit.get("theta")
    if theta is None:
        return None
    candidates = [c for c in fit.get("candidates", []) if c.get("Q") == 128 and c.get("theta") == theta]
    if not candidates:
        return None
    # The chosen source disambiguates wrappers at an exactly identical point.
    return next((c for c in candidates if c.get("source") == fit.get("chosen_source")), candidates[0])


def _underlying(candidate, candidates):
    if candidate.get("source") != "quadrature_audit":
        return candidate
    source = candidate.get("coarse_source")
    return next((c for c in candidates if c.get("Q") == 64 and c.get("source") == source
                 and c.get("theta") == candidate.get("theta")), None)


def quadrature_pair(low, high, scales, W, lower, upper):
    gL, gH = np.asarray(low["values"]) / scales, np.asarray(high["values"]) / scales
    JL, JH = np.asarray(low["jacobian"]) / scales[:, None], np.asarray(high["jacobian"]) / scales[:, None]
    rH = np.asarray(high["scaled_residual"])
    dg, dJ = gL - gH, JL - JH
    R = np.linalg.cholesky(W).T
    exact = -2 * (dJ.T @ W @ rH - JH.T @ W @ dg - dJ.T @ W @ dg)
    gradL, gradH = -2 * JL.T @ W @ (rH - dg), -2 * JH.T @ W @ rH
    bound = 2 * (np.linalg.norm(R @ dJ, 2) * np.linalg.norm(R @ rH) +
                 np.linalg.norm(R @ JH, 2) * np.linalg.norm(R @ dg) +
                 np.linalg.norm(R @ dJ, 2) * np.linalg.norm(R @ dg))
    objective_bound = 2 * np.linalg.norm(R @ rH) * np.linalg.norm(R @ dg) + np.linalg.norm(R @ dg) ** 2
    kL, kH = independent_kkt(high["theta"], gradL, lower, upper), independent_kkt(high["theta"], gradH, lower, upper)
    return {"status": "same_point_saved_Q64_Q128", "moment_delta_inf": float(np.max(np.abs(dg))),
            "gradient_delta_inf": float(np.max(np.abs(gradL - gradH))),
            "gradient_delta_2": float(np.linalg.norm(gradL - gradH)), "gradient_bound_14": float(bound),
            "gradient_identity_error": float(np.max(np.abs(gradL - gradH - exact))),
            "objective_bound_15": float(objective_bound),
            "mapping_delta_2": float(np.linalg.norm(kL["mapping"] - kH["mapping"])),
            "mapping_bound_16": float(np.linalg.norm(gradL - gradH)),
            "Q64_kkt_passed": kL["passed"], "Q128_kkt_passed": kH["passed"],
            "classification_changed": kL["passed"] != kH["passed"],
            "gradient_difference_exceeds_KKT_tolerance": bool(np.max(np.abs(gradL - gradH)) > 1e-6),
            "is_certified_infinite_order_error_bound": False}


def diagnose_saved_fit(fit, observed, method, n):
    """Use saved g/J/W first; do not evaluate populations or optimize."""
    if method == "B0":
        return {"diagnostic_status": "NA_legacy_c_tau_b_schema", "old_legal": fit.get("legal_output"),
                "old_status": fit.get("status"), "legacy_stationarity": fit.get("kkt"),
                "new_schema_kkt_passed": None, "global_certified": False}
    c = _selected_candidate(fit)
    if c is None:
        return {"diagnostic_status": "saved_Q128_candidate_missing", "new_schema_kkt_passed": None,
                "global_certified": False}
    name = MOMENTS[method]
    ix = list(MOMENT_SETS[name]); scales = SCALES[ix]
    X, theta, W = np.asarray(observed)[ix], np.asarray(fit["theta"], float), np.asarray(fit["weight"], float)
    lower, upper = np.array([-8., 0., 0.]), np.array([5., 6.25, min(4., math.comb(n - 1, 2))])
    r = (X - np.asarray(c["values"])) / scales
    J = np.asarray(c["jacobian"]) / scales[:, None]
    Q, gradient = float(r @ W @ r), -2 * J.T @ W @ r
    R = np.linalg.cholesky(W).T; z, B = R @ r, R @ J
    Qfactor, gfactor = float(z @ z), -2 * B.T @ z
    rl, jl, wl = r.astype(np.longdouble), J.astype(np.longdouble), W.astype(np.longdouble)
    Qlong, glong = float(rl @ wl @ rl), np.asarray(-2 * jl.T @ wl @ rl, float)
    fixed = tuple(int(k) for k in fit.get("fixed_coordinates", {}))
    kkt = independent_kkt(theta, gradient, lower, upper, fixed)
    active = kkt["active_lower"] | kkt["active_upper"]
    free = ~active
    free[list(fixed)] = False
    Hgn = 2 * B.T @ B
    underlying = _underlying(c, fit.get("candidates", []))
    resource, audit = fit.get("resources", {}), fit.get("quadrature_audit", {})
    spare_calls = resource.get("max_population_calls", 0) - resource.get("population_calls", 0)
    spare_seconds = resource.get("time_limit", 0) - resource.get("wall_seconds", 0)
    low = next((o for o in fit.get("candidates", []) if o.get("Q") == 64 and o.get("theta") == c["theta"]), None)
    quad = quadrature_pair(low, c, scales, W, lower, upper) if low else {"status": "same_point_Q64_unavailable"}
    tags = []
    if not kkt["passed"] and underlying is not None and underlying.get("optimizer_status") in (0, 1, 2, 3, 4):
        tags.append("termination_mismatch")
    if not kkt["passed"] and spare_calls > 0 and spare_seconds > 0 and not audit.get("polish_attempted", False):
        tags.append("budget_fragmented")
    if quad.get("classification_changed"):
        tags.append("integration_sensitive")
    if max(np.max(np.abs(gradient - gfactor)), np.max(np.abs(gradient - glong))) > 1e-7:
        tags.append("cancellation_sensitive")
    bs, bfs = spectrum(B), spectrum(B[:, free])
    if not bs["full_column_rank"] or not bfs["full_column_rank"]:
        tags.append("weak_direction")
    saved_kkt = fit.get("kkt", {})
    return {"diagnostic_status": "saved_arrays_recomputed", "moment_set": name,
            "old_legal": fit.get("legal_output"), "old_status": fit.get("status"), "theta": theta,
            "canonical_Q": Q, "Q_saved_difference": Q - fit["objective"],
            "canonical_gradient": gradient, "gradient_saved_difference_inf": float(np.max(np.abs(gradient - c["gradient_full"]))),
            "residual_saved_difference_inf": float(np.max(np.abs(r - c["scaled_residual"]))),
            "new_schema_kkt_passed": kkt["passed"], "canonical_KKT": kkt["norm_inf"],
            "KKT_saved_difference": kkt["norm_inf"] - saved_kkt["projected_gradient_inf"],
            "mapping": kkt["mapping"], "gradient_norm_2": float(np.linalg.norm(gradient)),
            "gradient_norm_inf": float(np.max(np.abs(gradient))), "gradient_sign": np.sign(gradient),
            "distance_to_lower": theta - lower, "distance_to_upper": upper - theta,
            "exact_b_zero": bool(theta[2] == 0), "near_b_zero": bool(theta[2] <= 1e-8),
            "active_lower": kkt["active_lower"], "active_upper": kkt["active_upper"],
            "truly_fixed": fixed, "free_columns": np.flatnonzero(free),
            "W_eigenvalues": np.linalg.eigvalsh(W), "W_condition": float(np.linalg.cond(W)),
            "J_spectrum": spectrum(J), "B_spectrum": bs, "B_free_spectrum": bfs,
            "white_residual_norm": float(np.linalg.norm(z)), "H_GN": Hgn,
            "H_GN_eigenvalues": np.linalg.eigvalsh(Hgn),
            "GN_schur": schur_diagnostic(Hgn, gradient, not np.any(active) and not fixed),
            "factor_Q": Qfactor, "factor_Q_difference": Qfactor - Q,
            "factor_gradient_difference_inf": float(np.max(np.abs(gradient - gfactor))),
            "longdouble_Q": Qlong, "longdouble_Q_difference": Qlong - Q,
            "longdouble_gradient_difference_inf": float(np.max(np.abs(gradient - glong))),
            "longdouble_mantissa_bits": int(np.finfo(np.longdouble).nmant),
            "selected_source": c.get("source"), "coarse_source": c.get("coarse_source"),
            "source_optimizer_status": underlying.get("optimizer_status") if underlying else None,
            "source_optimizer_message": underlying.get("optimizer_message") if underlying else None,
            "source_optimizer_success": underlying.get("optimizer_success") if underlying else None,
            "source_nfev": underlying.get("nfev") if underlying else None,
            "source_provenance_found": underlying is not None,
            "wrapper_optimizer_success": c.get("optimizer_success"), "available_calls": spare_calls,
            "available_seconds": spare_seconds, "old_population_calls": resource.get("population_calls"),
            "old_wall_seconds": resource.get("wall_seconds"), "old_audit_complete": audit.get("complete"),
            "old_polish_attempted": audit.get("polish_attempted"), "quadrature": quad,
            "cause_tags": tags or ["unresolved"], "global_certified": False,
            "parameter_error_bound_status": "not_certified",
            "Hessian_status": "not_in_predeclared_diagnostic_prefix",
            "Q256_status": "not_run_optional_resource_scope"}


def finite_difference_hessian(n, theta, observed, name, W, steps=(1e-4, 5e-5)):
    """Independent differences of canonical gradient, with legal one-sided stencils."""
    theta = np.asarray(theta, float); ix = list(MOMENT_SETS[name]); scales = SCALES[ix]
    X = np.asarray(observed)[ix]
    lower, upper = np.array([-8., 0., 0.]), np.array([5., 6.25, min(4., math.comb(n - 1, 2))])
    calls = 0
    cache = {}
    def grad(point):
        nonlocal calls
        key = tuple(point)
        if key not in cache:
            pop = population_selected_moments(n, point, name, Q=128)
            rr = (X - pop["values"]) / scales
            cache[key] = -2 * (pop["jacobian"] / scales[:, None]).T @ W @ rr
            calls += 1
        return cache[key]
    g0 = grad(theta)
    estimates = []
    for relative in steps:
        H = np.zeros((3, 3)); modes = []; widths = []
        for j in range(3):
            h = relative * max(1., abs(theta[j])); e = np.eye(3)[j] * h
            if theta[j] - h >= lower[j] and theta[j] + h <= upper[j]:
                H[:, j] = (grad(theta + e) - grad(theta - e)) / (2 * h); modes.append("central")
            elif theta[j] + 2 * h <= upper[j]:
                H[:, j] = (-3 * g0 + 4 * grad(theta + e) - grad(theta + 2 * e)) / (2 * h); modes.append("forward_3point")
            elif theta[j] - 2 * h >= lower[j]:
                H[:, j] = (3 * g0 - 4 * grad(theta - e) + grad(theta - 2 * e)) / (2 * h); modes.append("backward_3point")
            else:
                raise ValueError("no legal finite difference stencil")
            widths.append(h)
        sym = (H + H.T) / 2
        estimates.append({"relative_step": relative, "coordinate_steps": widths, "stencils": modes,
                          "raw": H, "symmetric": sym, "eigenvalues": np.linalg.eigvalsh(sym),
                          "antisymmetry_fro": float(np.linalg.norm(H - H.T)),
                          "antisymmetry_relative": float(np.linalg.norm(H - H.T) / max(1., np.linalg.norm(H)))})
    relative_change = float(np.linalg.norm(estimates[0]["symmetric"] - estimates[1]["symmetric"]) /
                            max(1., np.linalg.norm(estimates[1]["symmetric"])))
    return {"status": "finite_difference_Q128_diagnostic", "estimates": estimates,
            "step_sensitivity_relative": relative_change, "population_calls": calls,
            "canonical_gradient_Q128": g0, "certified_neighborhood_gamma": None,
            "parameter_error_bound_status": "not_certified", "global_certified": False}


def hessian_job(job):
    from threadpoolctl import threadpool_limits
    started = time.monotonic()
    with threadpool_limits(limits=1):
        p = read_frozen(job["checkpoint"], job["checkpoint_sha256"])
        results = []
        for method in MODERN:
            fit = p["fits"][method]
            d = finite_difference_hessian(p["scenario"]["n"], fit["theta"],
                p["observed_moments_recomputed_from_G"], MOMENTS[method], np.asarray(fit["weight"]))
            results.append({"scenario_id": p["scenario"]["id"], "replicate": p["replicate"], "method": method,
                            "graph_hash": p["original_record"]["graph_hash"], **d})
    return {"results": results, "wall_seconds": time.monotonic() - started, "optimization_calls": 0,
            "new_simulated_graphs": 0}


def risk_summary(payloads):
    grouped = defaultdict(list)
    for p in payloads:
        for row in p["rows"]:
            grouped[(row["scenario_id"], row["method"])].append(row)
    rows = []
    for (sid, method), group in sorted(grouped.items()):
        row = {"scenario_id": sid, "method": method, "planned": 30, "defined": len(group),
               "legal": sum(bool(r["legal_output"]) for r in group), "n": group[0]["n"],
               "tau": group[0]["true_tau"], "true_b": group[0]["true_b"]}
        for key in ("b", "a", "c", "v", "tau"):
            values = np.array([r[key + "_error"] for r in group], float)
            row.update({key + "_bias": float(np.mean(values)), key + "_MAE": float(np.mean(abs(values))),
                        key + "_MSE": float(np.mean(values ** 2)), key + "_RMSE": float(np.sqrt(np.mean(values ** 2)))})
        bhat = np.array([r["b_hat"] for r in group])
        row.update(b_mean=float(bhat.mean()), b_gt_point1=int(np.sum(bhat > .1)),
                   b_exact_zero=int(np.sum(bhat == 0)), b_near_zero=int(np.sum(bhat <= 1e-8)),
                   b_p90=float(np.quantile(bhat, .9)), b_max=float(bhat.max()))
        rows.append(row)
    return rows
