"""Independent fixed-weight algebra and three-parameter constraint diagnostics.

All arrays supplied to one operation must use the same moment coordinates.
These are local/linear diagnostics, never finite-sample optimality claims.
No graph, truth object, or simulator is used by this module.
"""
from __future__ import annotations

from itertools import product
import numpy as np
from scipy.linalg import eigh


def _matrix(value, name, size=None):
    a = np.asarray(value, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be a finite square matrix")
    if size is not None and a.shape != (size, size):
        raise ValueError(f"{name} has the wrong dimension")
    if not np.allclose(a, a.T, rtol=1e-12, atol=1e-14):
        raise ValueError(f"{name} must be symmetric")
    return (a + a.T) / 2


def _spd(value, name, size=None):
    a = _matrix(value, name, size)
    try:
        root = np.linalg.cholesky(a).T
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"{name} must be positive definite") from exc
    return a, root


def _vector(value, name, size):
    a = np.asarray(value, dtype=float)
    if a.shape != (size,) or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be a finite vector of length {size}")
    return a


def fixed_weight_linear_map(J, W, residual=None, covariance=None, *, rank_rtol=1e-10):
    """Return A_W, H and optional linear error/variance, refusing weak rank.

    Rank is assessed on W**(1/2) J before forming normal equations. A is
    calculated by its SVD, avoiding an explicit inverse of J' W J.
    """
    j = np.asarray(J, dtype=float)
    if j.ndim != 2 or not np.all(np.isfinite(j)) or not j.shape[1]:
        raise ValueError("J must be a finite p by d matrix")
    if not 0 < rank_rtol < 1:
        raise ValueError("rank_rtol must be in (0,1)")
    w, root = _spd(W, "W", j.shape[0])
    u, singular, vt = np.linalg.svd(root @ j, full_matrices=False)
    rank = int(np.count_nonzero(singular > rank_rtol * singular[0])) if singular.size and singular[0] else 0
    out = {"status": "ok", "rank": rank, "singular_values": singular,
           "rank_rtol": rank_rtol, "H": j.T @ w @ j, "A": None,
           "coordinates": "caller_supplied_common_moment_units", "global_certified": False}
    if rank < j.shape[1]:
        out["status"] = "rank_deficient"
        return out
    a = (vt.T / singular) @ u.T @ root
    out.update(A=a, unit_response=a @ j,
               unit_response_error=float(np.max(np.abs(a @ j - np.eye(j.shape[1])))),
               condition_number=float(singular[0] / singular[-1]))
    if residual is not None:
        out["linear_error"] = a @ _vector(residual, "residual", j.shape[0])
    if covariance is not None:
        sigma = _matrix(covariance, "covariance", j.shape[0])
        if np.linalg.eigvalsh(sigma).min() < -1e-12 * max(1., np.linalg.norm(sigma, 2)):
            raise ValueError("covariance must be positive semidefinite")
        out["variance"] = a @ sigma @ a.T
    return out


def gmm_optimality_identity(J, W, covariance, *, rank_rtol=1e-10):
    """Audit V_W-V_*=(A_W-A_*) Sigma (A_W-A_*)' for fixed full-rank J."""
    sigma, _ = _spd(covariance, "covariance")
    current = fixed_weight_linear_map(J, W, covariance=sigma, rank_rtol=rank_rtol)
    optimal = fixed_weight_linear_map(J, np.linalg.solve(sigma, np.eye(len(sigma))),
                                      covariance=sigma, rank_rtol=rank_rtol)
    if current["status"] != "ok" or optimal["status"] != "ok":
        return {"status": "rank_deficient", "current": current, "optimal": optimal}
    difference = current["A"] - optimal["A"]
    remainder = difference @ sigma @ difference.T
    variance_difference = current["variance"] - optimal["variance"]
    return {"status": "ok", "A": current["A"], "A_optimal": optimal["A"],
            "variance": current["variance"], "optimal_variance": optimal["variance"],
            "variance_difference": variance_difference, "psd_remainder": remainder,
            "identity_max_error": float(np.max(np.abs(variance_difference - remainder))),
            "remainder_min_eigenvalue": float(np.linalg.eigvalsh(remainder).min()),
            "fixed_J_and_weight_only": True, "finite_sample_mse_claim": False}


def covariance_mismatch_diagnostic(J, working_covariance, reference_covariance, *,
                                   target_index=-1, rank_rtol=1e-10):
    """Generalized spectral bounds and target variance relative to a reference.

    The reference is not silently called the true population covariance.
    epsilon >= 1 is retained; the symmetric epsilon bound then is unavailable.
    """
    reference, _ = _spd(reference_covariance, "reference_covariance")
    working, _ = _spd(working_covariance, "working_covariance", len(reference))
    eigenvalues = eigh(working, reference, eigvals_only=True)
    lower, upper = float(eigenvalues[0]), float(eigenvalues[-1])
    epsilon = float(np.max(np.abs(eigenvalues - 1)))
    out = {"status": "ok", "generalized_eigenvalues": eigenvalues,
           "lower": lower, "upper": upper, "general_bound": upper / lower,
           "epsilon": epsilon, "epsilon_bound_available": epsilon < 1,
           "epsilon_bound": (1 + epsilon) / (1 - epsilon) if epsilon < 1 else None,
           "reference_is_estimated_or_supplied": True, "controls_J_mismatch": False}
    identity = gmm_optimality_identity(J, np.linalg.solve(working, np.eye(len(working))),
                                       reference, rank_rtol=rank_rtol)
    if identity["status"] != "ok":
        out.update(status="rank_deficient", variance_ratio=None)
        return out
    d = identity["A"].shape[0]
    if not -d <= target_index < d:
        raise ValueError("target_index is outside parameter coordinates")
    out.update(target_index=target_index % d, target_weight=identity["A"][target_index],
               optimal_target_weight=identity["A_optimal"][target_index],
               reference_variance=float(identity["variance"][target_index, target_index]),
               optimal_reference_variance=float(identity["optimal_variance"][target_index, target_index]))
    out["variance_ratio"] = out["reference_variance"] / out["optimal_reference_variance"]
    return out


def box_kkt_diagnostic(theta, gradient, lower, upper, *, gradient_step=None,
                       parameter_scale=None, objective_scale=1., atol=1e-8,
                       boundary_atol=1e-10):
    """Box KKT signs and Euclidean projected gradient with positive diagonal D.

    A non-diagonal preconditioner requires a different metric projection and
    is deliberately rejected. objective_scale records canonical rescaling.
    Equal lower/upper bounds are equality constraints, with unrestricted sign.
    """
    x = np.asarray(theta, dtype=float)
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError("theta must be a finite vector")
    d = len(x)
    g = _vector(gradient, "gradient", d)
    lo, hi = np.broadcast_to(lower, (d,)).astype(float), np.broadcast_to(upper, (d,)).astype(float)
    if np.any(np.isnan(lo)) or np.any(np.isnan(hi)) or np.any(lo > hi):
        raise ValueError("invalid box bounds")
    if not np.isfinite(objective_scale) or objective_scale <= 0 or atol <= 0 or boundary_atol < 0:
        raise ValueError("scales/tolerances must be positive")
    step = np.ones(d) if gradient_step is None else np.asarray(gradient_step, dtype=float)
    if step.ndim == 2:
        if step.shape != (d, d) or not np.array_equal(step, np.diag(np.diag(step))):
            raise ValueError("Euclidean box projection requires a positive diagonal gradient_step")
        step = np.diag(step)
    if step.shape != (d,) or np.any(~np.isfinite(step)) or np.any(step <= 0):
        raise ValueError("gradient_step must be positive diagonal")
    scale = np.ones(d) if parameter_scale is None else _vector(parameter_scale, "parameter_scale", d)
    if np.any(scale <= 0):
        raise ValueError("parameter_scale must be positive")
    canonical_gradient = g / objective_scale
    mapping = x - np.clip(x - step * canonical_gradient, lo, hi)
    active_lower = np.isfinite(lo) & (x <= lo + boundary_atol)
    active_upper = np.isfinite(hi) & (x >= hi - boundary_atol)
    fixed = lo == hi
    sign_violation = np.abs(canonical_gradient)
    sign_violation[active_lower] = np.maximum(-canonical_gradient[active_lower], 0.)
    sign_violation[active_upper] = np.maximum(canonical_gradient[active_upper], 0.)
    sign_violation[fixed] = 0.
    feasible = bool(np.all(x >= lo - boundary_atol) and np.all(x <= hi + boundary_atol))
    norm = float(np.max(np.abs(mapping / scale), initial=0.))
    return {"status": "ok" if feasible and norm <= atol else "kkt_not_satisfied",
            "feasible": feasible, "gradient": g, "canonical_gradient": canonical_gradient,
            "gradient_mapping": mapping, "scaled_gradient_mapping": mapping / scale,
            "projected_gradient_inf": norm, "sign_violation": sign_violation,
            "sign_violation_inf": float(np.max(sign_violation, initial=0.)),
            "active_lower": active_lower, "active_upper": active_upper, "fixed": fixed,
            "gradient_step": step, "parameter_scale": scale, "objective_scale": objective_scale,
            "atol": atol, "boundary_atol": boundary_atol,
            "is_necessary_condition_only": True}


def solve_local_constrained_quadratic(J, W, residual, box_or_cone=None, *,
                                       lower=None, upper=None, rank_rtol=1e-10,
                                       kkt_tolerance=1e-8):
    """Solve a <=3 dimensional box/cone linearized problem by face enumeration.

    Bounds constrain the *increment*. For a translated parameter box pass
    lower=theta_min-theta_star, upper=theta_max-theta_star. A tangent cone can
    be supplied as {'kind':'cone','active_lower':[...], 'active_upper':[...]},
    where the lists contain coordinate indices. Every feasible face optimum
    is checked with the full H metric; coordinate clipping is never used.
    """
    j = np.asarray(J, dtype=float)
    if j.ndim != 2 or not 1 <= j.shape[1] <= 3:
        raise ValueError("the independent QP supports one to three parameters")
    d = j.shape[1]
    lin = fixed_weight_linear_map(j, W, residual, rank_rtol=rank_rtol)
    if lin["status"] != "ok":
        return {**lin, "solution": None, "global_certified": False}
    if box_or_cone is not None:
        if lower is not None or upper is not None:
            raise ValueError("supply box_or_cone or explicit bounds, not both")
        if isinstance(box_or_cone, dict):
            kind = box_or_cone.get("kind", "box")
            if kind == "cone":
                lower, upper = np.full(d, -np.inf), np.full(d, np.inf)
                for k in box_or_cone.get("active_lower", []):
                    lower[int(k)] = 0.
                for k in box_or_cone.get("active_upper", []):
                    upper[int(k)] = 0.
            elif kind == "box":
                lower, upper = box_or_cone.get("lower"), box_or_cone.get("upper")
            else:
                raise ValueError("kind must be box or cone")
        else:
            lower, upper = box_or_cone
            kind = "box"
    else:
        kind = "box" if lower is not None or upper is not None else "unconstrained"
    lo = np.full(d, -np.inf) if lower is None else np.broadcast_to(lower, (d,)).astype(float)
    hi = np.full(d, np.inf) if upper is None else np.broadcast_to(upper, (d,)).astype(float)
    if np.any(np.isnan(lo)) or np.any(np.isnan(hi)) or np.any(lo > hi):
        raise ValueError("invalid increment bounds")
    epsilon = _vector(residual, "residual", len(j))
    w, _ = _spd(W, "W", len(j))
    h = lin["H"]
    rhs = j.T @ w @ epsilon
    choices = [["fixed"] if lo[k] == hi[k] else
               ["free"] + (["lower"] if np.isfinite(lo[k]) else []) +
               (["upper"] if np.isfinite(hi[k]) else []) for k in range(d)]
    candidates = []
    for active in product(*choices):
        fixed = np.array([k for k in range(d) if active[k] != "free"], dtype=int)
        free = np.array([k for k in range(d) if active[k] == "free"], dtype=int)
        x = np.zeros(d)
        for k in fixed:
            x[k] = hi[k] if active[k] == "upper" else lo[k]
        if len(free):
            x[free] = np.linalg.solve(h[np.ix_(free, free)], rhs[free] - h[np.ix_(free, fixed)] @ x[fixed])
        if np.any(x < lo - kkt_tolerance) or np.any(x > hi + kkt_tolerance):
            continue
        gradient = 2 * (h @ x - rhs)
        kkt = box_kkt_diagnostic(x, gradient, lo, hi, atol=kkt_tolerance,
                                 boundary_atol=kkt_tolerance)
        if kkt["sign_violation_inf"] > kkt_tolerance:
            continue
        r = epsilon - j @ x
        candidates.append((float(r @ w @ r), tuple(active), x, kkt))
    if not candidates:
        return {"status": "numerical_kkt_failure", "solution": None, "H": h,
                "unconstrained_solution": lin["linear_error"], "global_certified": False}
    objective, active, solution, kkt = min(candidates, key=lambda item: (item[0], item[1]))
    return {"status": "ok", "solution": solution, "unconstrained_solution": lin["linear_error"],
            "H": h, "A": lin["A"], "objective": objective, "active_set": active,
            "kkt": kkt, "feasible_stationary_faces": len(candidates),
            "constraint_kind": kind, "lower": lo, "upper": hi,
            "global_certified": True, "certification_scope": "supplied_strictly_convex_linear_QP_only"}


def exact_error_decomposition(true_theta, estimate, observed, population_true,
                              population_estimate, J, W, *, rank_rtol=1e-10):
    """Exact general-p identity delta=A eps-A R_T-A r_fit, with cross terms.

    This is an evaluation-only algebra utility. Infinite closure coordinates
    and weak-rank J return an undefined status rather than finite surrogates.
    """
    truth, fitted = np.asarray(true_theta, dtype=float), np.asarray(estimate, dtype=float)
    if truth.ndim != 1 or fitted.shape != truth.shape:
        raise ValueError("true_theta and estimate must have the same vector shape")
    if not np.all(np.isfinite(truth)) or not np.all(np.isfinite(fitted)):
        return {"status": "undefined_infinite_parameter", "decomposition_defined": False}
    j = np.asarray(J, dtype=float)
    if j.ndim != 2 or j.shape[1] != len(truth):
        raise ValueError("J has incompatible parameter coordinates")
    p = len(j)
    x = _vector(observed, "observed", p)
    g0 = _vector(population_true, "population_true", p)
    gh = _vector(population_estimate, "population_estimate", p)
    linear = fixed_weight_linear_map(j, W, rank_rtol=rank_rtol)
    if linear["status"] != "ok":
        return {"status": "rank_deficient", "decomposition_defined": False, "linear": linear}
    a, delta = linear["A"], fitted - truth
    epsilon, taylor, fit = x - g0, gh - g0 - j @ delta, x - gh
    parts = np.stack((a @ epsilon, -a @ taylor, -a @ fit))
    squares = parts ** 2
    crosses = np.stack((2 * parts[0] * parts[1], 2 * parts[0] * parts[2], 2 * parts[1] * parts[2]))
    return {"status": "ok", "decomposition_defined": True, "A": a, "delta": delta,
            "epsilon": epsilon, "taylor_remainder": taylor, "fit_residual": fit,
            "linear": parts[0], "curvature": parts[1], "fit": parts[2],
            "parts": parts, "squared_terms": squares, "cross_terms": crosses,
            "cross_term_names": ["linear_curvature", "linear_fit", "curvature_fit"],
            "reconstructed_delta": parts.sum(axis=0),
            "reconstructed_squared_error": squares.sum(axis=0) + crosses.sum(axis=0),
            "identity_max_error": float(np.max(np.abs(delta - parts.sum(axis=0)))),
            "independence_assumed": False, "information_regime": "evaluation_algebra_only"}
