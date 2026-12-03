"""Independent R0 diagnostics do not call an optimizer or alter a saved fit."""
from copy import deepcopy
import numpy as np

from ihr.stage4_s2r_diagnostics import (diagnose_saved_fit, independent_kkt,
    quadrature_pair, schur_diagnostic, spectrum, finite_difference_hessian)


def test_saved_fit_recomputed_and_wrapper_provenance_preserved():
    theta = [1., 2., .5]
    values = np.array([7., 70., 5.])
    scales = np.array([7., 70., 5.])
    J = np.diag(scales)
    residual = np.array([.1, -.2, .3])
    X = values + scales * residual
    g = -2 * residual
    low = {"theta": theta, "values": values.tolist(), "jacobian": J.tolist(),
        "scaled_residual": residual.tolist(), "objective": float(residual @ residual),
        "gradient_full": g.tolist(), "Q": 64, "source": "public_multistart_0",
        "optimizer_status": 2, "optimizer_message": "ftol", "optimizer_success": True, "nfev": 5}
    high = {**low, "Q": 128, "source": "quadrature_audit", "coarse_source": low["source"]}
    high.pop("optimizer_status"); high.pop("optimizer_message"); high.pop("nfev")
    norm = independent_kkt(theta, g, [-8, 0, 0], [5, 6.25, 4])["norm_inf"]
    fit = {"theta": theta, "candidates": [low, high], "chosen_source": "quadrature_audit",
        "legal_output": True, "objective": high["objective"], "weight": np.eye(3).tolist(),
        "kkt": {"projected_gradient_inf": norm}, "quadrature_audit": {"complete": True},
        "resources": {"max_population_calls": 300, "population_calls": 100, "time_limit": 30., "wall_seconds": 2.}}
    before = deepcopy(fit)
    d = diagnose_saved_fit(fit, X, "B1", 100)
    assert fit == before
    assert d["Q_saved_difference"] < 1e-15
    assert d["source_optimizer_status"] == 2
    assert d["source_nfev"] == 5
    assert not d["new_schema_kkt_passed"]
    assert {"termination_mismatch", "budget_fragmented"}.issubset(d["cause_tags"])
    assert d["parameter_error_bound_status"] == "not_certified"


def test_legacy_new_schema_is_na_not_zero_pass():
    d = diagnose_saved_fit({"legal_output": True, "kkt": {"passed": True}}, [1, 2, 3], "B0", 100)
    assert d["new_schema_kkt_passed"] is None
    assert d["legacy_stationarity"]["passed"]


def test_saved_quadrature_perturbation_bounds_and_mapping_nonexpansiveness():
    rng = np.random.default_rng(4)
    JH, rH, dg, dJ = rng.normal(size=(5, 3)), rng.normal(size=5), rng.normal(size=5) * 1e-5, rng.normal(size=(5, 3)) * 1e-5
    A = rng.normal(size=(5, 5)); W = A.T @ A + np.eye(5)
    high = {"theta": [1., .2, 0.], "values": np.zeros(5), "jacobian": JH, "scaled_residual": rH}
    low = {"values": dg, "jacobian": JH + dJ}
    q = quadrature_pair(low, high, np.ones(5), W, np.array([-8, 0, 0]), np.array([5, 6.25, 4]))
    assert q["gradient_identity_error"] < 1e-13
    assert q["gradient_delta_2"] <= q["gradient_bound_14"] + 1e-13
    assert q["mapping_delta_2"] <= q["mapping_bound_16"] + 1e-13
    assert not q["is_certified_infinite_order_error_bound"]


def test_rank_and_schur_report_boundaries_and_weakness_without_fake_bounds():
    assert spectrum(np.ones((5, 3)))["condition_is_infinite"]
    assert spectrum(np.empty((5, 0)))["columns"] == 0
    H = np.array([[4., 1., 1.], [1., 3., .5], [1., .5, 2.]])
    d = schur_diagnostic(H, [1., 2., 3.], True)
    assert d["status"] == "ok_local_diagnostic"
    delta = np.linalg.solve(H, -np.array([1., 2., 3.]))
    assert abs(d["suggested_db"] - delta[2]) < 1e-14
    assert not d["certified_parameter_error"]
    assert schur_diagnostic(H, [1., 2., 3.], False)["status"] == "not_applicable_boundary"
    assert schur_diagnostic(np.diag([1., 0., 1.]), [1., 2., 3.], True)["status"] == "weak_or_nonpositive_nuisance"


def test_full_hessian_contains_residual_curvature_and_legal_boundary_stencil(monkeypatch):
    import ihr.stage4_s2r_diagnostics as module
    scales = np.array([7., 70., 5.])
    points = []
    def population(n, theta, name, Q):
        theta = np.asarray(theta)
        assert Q == 128 and np.all(theta >= [-8, 0, 0])
        points.append(theta.copy())
        return {"values": scales * theta ** 2, "jacobian": np.diag(scales * 2 * theta)}
    monkeypatch.setattr(module, "population_selected_moments", population)
    theta = np.array([1., 0., .5])
    result = finite_difference_hessian(100, theta, np.zeros(3), "RE3", np.eye(3))
    # Q=sum theta_j^4, H=diag(12 theta_j^2), whereas H_GN=diag(8 theta_j^2).
    np.testing.assert_allclose(result["estimates"][-1]["symmetric"], np.diag(12 * theta ** 2), atol=1e-7)
    assert result["estimates"][-1]["stencils"][1] == "forward_3point"
    assert result["parameter_error_bound_status"] == "not_certified"
    assert result["population_calls"] == len(points)
