"""Local moment information, with raw rank failures kept separate from ridge.

This is information in a linearized moment experiment, not full-graph Fisher
information or a confidence-coverage guarantee. At tau=0 the caller must supply
the one-sided v=tau**2 Jacobian; a zero tau column cannot be relabelled v.
All principal responses, weights and variances are in the original input units.
"""
from __future__ import annotations

import math
from numbers import Integral

import numpy as np


def _scales(values, size, name):
    result = np.ones(size) if values is None else np.asarray(values, dtype=float)
    if result.shape != (size,) or not np.isfinite(result).all() or np.any(result <= 0):
        raise ValueError(f"{name} must contain {size} positive finite values")
    return result


def _inputs(jacobian, covariance, nuisance_indices, target_index, moment_scales, parameter_scales, rcond):
    J, S = np.asarray(jacobian, dtype=float), np.asarray(covariance, dtype=float)
    if J.ndim != 2 or min(J.shape) == 0 or not np.isfinite(J).all():
        raise ValueError("jacobian must be a nonempty finite matrix")
    m, p = J.shape
    if S.shape != (m, m) or not np.isfinite(S).all():
        raise ValueError("covariance must be a finite square matrix matching moment rows")
    indices = list(nuisance_indices)
    if any(isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < p for i in indices):
        raise ValueError("Invalid nuisance parameter index")
    if len(set(indices)) != len(indices):
        raise ValueError("Nuisance parameter indices must be distinct")
    if isinstance(target_index, bool) or not isinstance(target_index, Integral) or not 0 <= target_index < p or target_index in indices:
        raise ValueError("Target index must be in range and distinct from nuisance indices")
    tolerance = float(rcond)
    if not math.isfinite(tolerance) or not 0 < tolerance < 1:
        raise ValueError("rcond must lie strictly between zero and one")
    return J, S, indices, int(target_index), _scales(moment_scales, m, "moment_scales"), _scales(parameter_scales, p, "parameter_scales"), tolerance


def _rank(singular, tolerance):
    threshold = tolerance * float(singular[0]) if len(singular) else 0.
    return int(np.count_nonzero(singular > threshold)), threshold


def _core(J, S, nuisance, target, scales, parameter_scales, rcond):
    Js = J / scales[:, None] * parameter_scales[None, :]
    Ss = S / scales[:, None] / scales[None, :]
    symmetry_error = float(np.max(np.abs(Ss - Ss.T)))
    symmetry_limit = 1e-12 + rcond * max(1., float(np.max(np.abs(Ss))))
    symmetric = symmetry_error <= symmetry_limit
    sym = (Ss + Ss.T) / 2
    eigen = np.linalg.eigvalsh(sym)
    cov_singular = np.linalg.svd(sym, compute_uv=False)
    cov_rank, cov_threshold = _rank(cov_singular, rcond)
    raw_nuisance_singular = np.linalg.svd(Js[:, nuisance], compute_uv=False)
    raw_active_singular = np.linalg.svd(Js[:, [*nuisance, target]], compute_uv=False)
    result = {
        "status": None, "information": None, "estimated_variance": None,
        "weights": None, "target_residual": None, "target_response": None,
        "nuisance_response": None, "nuisance_projection_coefficients": None,
        "J_eta": J[:, nuisance].tolist(), "target_jacobian": J[:, target].tolist(),
        "nuisance_indices": nuisance, "target_index": target,
        "rank": {"covariance": cov_rank, "nuisance": None, "active_jacobian": None,
                 "raw_nuisance": _rank(raw_nuisance_singular, rcond)[0],
                 "raw_active_jacobian": _rank(raw_active_singular, rcond)[0]},
        "singular_values": {"covariance": cov_singular.tolist(), "nuisance": None, "active_jacobian": None,
                            "raw_nuisance": raw_nuisance_singular.tolist(),
                            "raw_active_jacobian": raw_active_singular.tolist()},
        "covariance_eigenvalues": eigen.tolist(), "covariance_symmetric": symmetric,
        "covariance_symmetry_error": symmetry_error,
        "covariance_positive_definite": bool(eigen[0] > 0),
        "rank_thresholds": {"covariance": cov_threshold},
        "rank_tolerance": rcond, "moment_scales": scales.tolist(),
        "parameter_scales": parameter_scales.tolist(),
        "scale_convention": "scaled g=g/moment_scales; theta=parameter_scales*scaled theta; principal outputs in original input units",
        "target_identified": False, "information_is_full_graph_fisher": False,
        "boundary_risk_theorem": False,
        "coordinate_note": "At tau=0 supply a one-sided v=tau^2 Jacobian; v is not exp(tau^2)-1.",
    }
    if not symmetric:
        result["status"] = "covariance_not_symmetric"
        return result
    if eigen[0] <= 0:
        result["status"] = "covariance_not_positive_definite"
        return result
    if cov_rank < len(S):
        result["status"] = "covariance_numerically_rank_deficient"
        return result
    L = np.linalg.cholesky(sym)
    Z = np.linalg.solve(L, Js)
    N, t = Z[:, nuisance], Z[:, target]
    U, singular, Vt = np.linalg.svd(N, full_matrices=False)
    nuisance_rank, nuisance_tol = _rank(singular, rcond)
    active_singular = np.linalg.svd(Z[:, [*nuisance, target]], compute_uv=False)
    active_rank, active_tol = _rank(active_singular, rcond)
    result["rank"].update(nuisance=nuisance_rank, active_jacobian=active_rank)
    result["singular_values"].update(nuisance=singular.tolist(), active_jacobian=active_singular.tolist())
    result["rank_thresholds"].update(nuisance=nuisance_tol, active_jacobian=active_tol)
    result["whitened_jacobian"] = Z.tolist()
    if nuisance_rank < len(nuisance):
        result["status"] = "nuisance_rank_deficient"
        return result
    beta = Vt.T @ ((U.T @ t) / singular) if len(nuisance) else np.zeros(0)
    residual = t - N @ beta
    info_scaled = float(residual @ residual)
    result["target_residual"] = (scales * (L @ residual) / parameter_scales[target]).tolist()
    result["whitened_target_residual"] = residual.tolist()
    result["nuisance_projection_coefficients"] = (parameter_scales[nuisance] / parameter_scales[target] * beta).tolist()
    result["residual_information_candidate"] = info_scaled / parameter_scales[target]**2
    if active_rank < len(nuisance) + 1:
        result["status"] = "target_rank_deficient"
        result["target_response_zero_to_rank_tolerance"] = True
        return result
    if not info_scaled > 0 or not math.isfinite(info_scaled):
        result["status"] = "nonfinite_or_zero_information"
        return result
    weights = parameter_scales[target] * np.linalg.solve(L.T, residual / info_scaled) / scales
    info = info_scaled / parameter_scales[target]**2
    variance = 1 / info
    direct_variance = float(weights @ ((S+S.T)/2) @ weights)
    result.update(status="ok", information=info, estimated_variance=variance,
        weights=weights.tolist(), target_response=float(weights @ J[:, target]),
        nuisance_response=(weights @ J[:, nuisance]).tolist(), target_identified=True,
        variance_from_weights=direct_variance,
        variance_identity_scaled_error=abs(variance-direct_variance)/max(1.,abs(variance)),
        scaled_coordinate_information=info_scaled,
        nuisance_constraint_max_abs=float(np.max(np.abs(weights @ J[:, nuisance]))) if nuisance else 0.,
        target_constraint_absolute_error=abs(float(weights @ J[:, target])-1.))
    return result


def _regularization(settings):
    if not isinstance(settings, dict):
        raise ValueError("regularization must be None or an explicit ridge/shrinkage dictionary")
    if set(settings) - {"ridge", "epsilon", "shrinkage", "lambda"}:
        raise ValueError("Unknown covariance regularization key")
    if "ridge" in settings and "epsilon" in settings:
        raise ValueError("Specify ridge or epsilon, not both")
    if "shrinkage" in settings and "lambda" in settings:
        raise ValueError("Specify shrinkage or lambda, not both")
    ridge = float(settings.get("ridge", settings.get("epsilon", 0.)))
    shrinkage = float(settings.get("shrinkage", settings.get("lambda", 0.)))
    if not math.isfinite(ridge) or ridge < 0 or not math.isfinite(shrinkage) or not 0 <= shrinkage <= 1:
        raise ValueError("ridge must be nonnegative; shrinkage must be in [0,1]")
    return {"ridge": ridge, "shrinkage": shrinkage, "coordinates": "standardized moment coordinates"}


def nuisance_adjusted_information(jacobian, covariance, nuisance_indices, target_index,
                                  regularization=None, *, moment_scales=None,
                                  parameter_scales=None, rcond=1e-10):
    """Minimum-variance contrast orthogonal to specified nuisance responses.

    Primary information is undefined unless the *raw* covariance is numerically
    SPD and the whitened nuisance-plus-target Jacobian has full column rank.
    Rank failure never silently invokes a pseudoinverse. Requested ridge or
    diagonal shrinkage yields a separate, explicitly working-model diagnostic.
    Unlisted parameter columns are treated as fixed, not hidden nuisances.
    """
    J, S, nuisance, target, scales, params, tolerance = _inputs(
        jacobian, covariance, nuisance_indices, target_index,
        moment_scales, parameter_scales, rcond)
    result = _core(J, S, nuisance, target, scales, params, tolerance)
    result["regularization"] = None
    result["working_information"] = None
    if regularization is not None:
        settings = _regularization(regularization)
        result["regularization"] = settings
        Ss = S / scales[:, None] / scales[None, :]
        working_scaled = (1-settings["shrinkage"])*Ss + settings["shrinkage"]*np.diag(np.diag(Ss)) + settings["ridge"]*np.eye(len(S))
        working = working_scaled * scales[:, None] * scales[None, :]
        diagnostic = _core(J, working, nuisance, target, scales, params, tolerance)
        diagnostic.update(is_true_information=False, covariance=working.tolist(),
                          interpretation="regularized working covariance; never a repair of the raw identification result")
        result["working_information"] = diagnostic
    return result


def moment_information_increment(jacobian, covariance, new_moment_jacobian,
                                 cross_covariance, new_variance,
                                 nuisance_indices, target_index, *, moment_scales=None,
                                 new_moment_scale=1., parameter_scales=None, rcond=1e-10):
    """Schur residual and PSD local information increment of one new moment.

    Exact redundancy to numerical tolerance is recorded explicitly. A singular
    augmented covariance with a nonzero residual derivative is outside the
    positive-definite theorem and is not assigned infinite information.
    """
    J, S, nuisance, target, scales, params, tolerance = _inputs(
        jacobian, covariance, nuisance_indices, target_index,
        moment_scales, parameter_scales, rcond)
    row, cross = np.asarray(new_moment_jacobian, dtype=float), np.asarray(cross_covariance, dtype=float)
    variance = float(new_variance)
    scale = float(new_moment_scale)
    if row.shape != (J.shape[1],) or cross.shape != (J.shape[0],) or not np.isfinite(row).all() or not np.isfinite(cross).all():
        raise ValueError("New moment response/cross covariance shape or finiteness mismatch")
    if not math.isfinite(variance) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("New variance must be finite and new_moment_scale positive")
    base = nuisance_adjusted_information(J, S, nuisance, target, moment_scales=scales, parameter_scales=params, rcond=tolerance)
    augmented_J = np.vstack([J, row])
    augmented_S = np.block([[S, cross[:, None]], [cross[None, :], np.array([[variance]])]])
    augmented = nuisance_adjusted_information(augmented_J, augmented_S, nuisance, target,
        moment_scales=np.r_[scales, scale], parameter_scales=params, rcond=tolerance)
    result = {"status": None, "base": base, "augmented": augmented,
        "schur_variance": None, "residual_jacobian": None,
        "information_matrix_base": None, "information_increment": None,
        "information_matrix_augmented": None, "increment_eigenvalues": None,
        "target_variance_reduction": None, "target_variance_reduction_fraction": None,
        "target_information_gain": None, "new_target_identification": False,
        "information_is_full_graph_fisher": False}
    if not base["covariance_symmetric"] or not base["covariance_positive_definite"] or base["rank"]["covariance"] < len(S):
        result["status"] = "base_covariance_invalid"
        return result
    Ss = ((S+S.T)/2) / scales[:, None] / scales[None, :]
    cross_scaled = cross / scales / scale
    L = np.linalg.cholesky(Ss)
    z_cross = np.linalg.solve(L, cross_scaled)
    Z = np.linalg.solve(L, J/scales[:, None])
    schur_scaled = variance/scale**2 - float(z_cross @ z_cross)
    residual_scaled = row/scale - z_cross @ Z
    schur = schur_scaled * scale**2
    residual = residual_scaled * scale
    base_matrix = Z.T @ Z
    result.update(schur_variance=schur, residual_jacobian=residual.tolist(),
                  information_matrix_base=base_matrix.tolist())
    threshold = tolerance * max(abs(variance/scale**2), float(z_cross@z_cross), np.finfo(float).tiny)
    response_threshold = tolerance * max(1., float(np.linalg.norm(row/scale)), float(np.linalg.norm(z_cross@Z)))
    if schur_scaled <= threshold:
        if abs(schur_scaled) <= threshold and np.linalg.norm(residual_scaled) <= response_threshold:
            result.update(status="redundant_new_moment", information_increment=np.zeros_like(base_matrix).tolist(),
                information_matrix_augmented=base_matrix.tolist(), increment_eigenvalues=[0.]*J.shape[1],
                target_information_gain=0. if base["status"] == "ok" else None,
                target_variance_reduction=0. if base["status"] == "ok" else None,
                target_variance_reduction_fraction=0. if base["status"] == "ok" else None,
                redundancy_is_to_numerical_tolerance=True)
        else:
            result["status"] = "nonpositive_or_unresolved_schur_variance"
        return result
    increment = np.outer(residual_scaled, residual_scaled) / schur_scaled
    total = base_matrix + increment
    eig = np.linalg.eigvalsh(increment)
    result.update(status="ok" if augmented["status"] == "ok" else "augmented_target_not_identified",
        information_increment=increment.tolist(), information_matrix_augmented=total.tolist(),
        increment_eigenvalues=eig.tolist(), schur_variance_scaled=schur_scaled)
    if augmented["covariance_positive_definite"] and augmented["rank"]["covariance"] == len(augmented_S):
        L_aug = np.linalg.cholesky(augmented_S / np.r_[scales,scale][:,None] / np.r_[scales,scale][None,:])
        Z_aug = np.linalg.solve(L_aug, augmented_J/np.r_[scales,scale][:,None])
        direct = Z_aug.T @ Z_aug
        result["block_identity_scaled_error"] = float(np.linalg.norm(total-direct)/max(1.,np.linalg.norm(direct)))
    if base["status"] == "ok" and augmented["status"] == "ok":
        reduction = base["estimated_variance"] - augmented["estimated_variance"]
        result.update(target_variance_reduction=reduction,
            target_variance_reduction_fraction=reduction/base["estimated_variance"],
            target_information_gain=augmented["information"]-base["information"])
    elif base["status"] in {"target_rank_deficient", "nuisance_rank_deficient"} and augmented["status"] == "ok":
        result["new_target_identification"] = True
    return result
