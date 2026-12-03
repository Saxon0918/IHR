"""Independent references for protocol R1 A/B/G/H; no graph simulations."""
import itertools

import numpy as np
import pytest
from scipy.optimize import least_squares

from ihr.stage4_s2r_math import (
    canonical_objective_gradient, whiten_fixed_weight, canonical_box_kkt,
    whitened_geometry, schur_diagnostic, finite_difference_hessian,
    conditional_parameter_error_bounds, quadrature_error_propagation,
    paired_displacement_diagnostic,
)


def _fixture():
    rng = np.random.default_rng(20261203091)
    a = rng.normal(size=(5, 5))
    w = a @ a.T + np.eye(5)
    j = rng.normal(size=(5, 3))
    return rng, w, j, rng.normal(size=5)


def test_A_canonical_whitening_gradient_q_half_and_coordinate_transform():
    rng, w, j, x = _fixture()
    theta = rng.normal(size=3)
    g = j @ theta
    out = canonical_objective_gradient(x, g, j, w)
    expected_q = sum((x[i] - g[i]) * w[i, k] * (x[k] - g[k]) for i, k in itertools.product(range(5), repeat=2))
    assert out["objective"] == pytest.approx(expected_q, abs=1e-12)
    assert out["root_weight"].T @ out["root_weight"] == pytest.approx(w, abs=1e-12)
    assert out["factor_objective"] == pytest.approx(out["objective"], abs=1e-12)
    assert out["scipy_cost"] == pytest.approx(out["objective"] / 2)
    # Numerical derivative uses the scalar objective expression, not the gradient implementation.
    def objective(t):
        r = x - j @ t
        return r @ w @ r
    h = 1e-5
    fd = np.array([(objective(theta + h * e) - objective(theta - h * e)) / (2 * h) for e in np.eye(3)])
    assert out["gradient"] == pytest.approx(fd, rel=1e-9, abs=1e-8)
    assert out["factor_gradient"] == pytest.approx(out["gradient"], abs=1e-12)
    scale, p = 13., np.array([.3, 2., 5.])
    transformed_fd = np.array([(objective(theta + h * p * e) - objective(theta - h * p * e)) / (2 * h * scale) for e in np.eye(3)])
    assert p * out["gradient"] / scale == pytest.approx(transformed_fd, abs=1e-8)
    assert 2 * ((out["B"] * p) / np.sqrt(scale)).T @ (-out["z"] / np.sqrt(scale)) == pytest.approx(p * out["gradient"] / scale)


def test_A_positive_scalar_optimization_does_not_rescale_canonical_kkt():
    _, w, j, x = _fixture()
    root = np.linalg.cholesky(w).T
    fits = [least_squares(lambda t: root @ (j @ t - x) / np.sqrt(s), np.zeros(3),
                          jac=lambda t: root @ j / np.sqrt(s), xtol=1e-13, ftol=1e-13, gtol=1e-13)
            for s in (1., 100.)]
    assert fits[0].x == pytest.approx(fits[1].x, abs=1e-10)
    for fit in fits:
        result = canonical_objective_gradient(x, j @ fit.x, j, w)
        assert canonical_box_kkt(fit.x, result["gradient"], [-10.] * 3, [10.] * 3)["passed"]


def test_A_covariance_factor_is_optional_equivalence_check_without_ridge():
    c = np.array([[3., 1.], [1., 2.]])
    w = np.linalg.solve(c, np.eye(2))
    out = whiten_fixed_weight(w, c)
    assert out["covariance_equivalent"]
    assert out["covariance_root"].T @ out["covariance_root"] == pytest.approx(w)
    assert not out["weight_modified"]
    assert np.array_equal(out["weight"], w)
    rejected = whiten_fixed_weight(w, 2 * c)
    assert not rejected["covariance_equivalent"] and rejected["covariance_root"] is None


@pytest.mark.parametrize("bad", [np.diag([1., -1.]), np.array([[1., 1.], [0., 1.]]), np.array([[1., np.nan], [np.nan, 1.]])])
def test_A_bad_weights_are_rejected(bad):
    with pytest.raises(ValueError):
        whiten_fixed_weight(bad)


def test_A_stress_rounding_paths_report_native_precision_and_not_integration():
    # A rotated, high-condition SPD weight exposes cancellation between moment directions.
    q, _ = np.linalg.qr(np.array([[1., 2., 3.], [-3., 4., 1.], [1., 0., 2.]]))
    w = (q * [1., 1e5, 1e10]) @ q.T
    r = q @ np.array([1., .2, 1e-5])
    j = np.array([[2., -1.], [1., 3.], [-1., 2.]])
    out = canonical_objective_gradient(r, np.zeros(3), j, w)
    # This exact spectral reference has only the input construction rounding error.
    expected = np.sum(np.array([1., 1e5, 1e10]) * (q.T @ r) ** 2)
    assert out["objective"] == pytest.approx(expected, rel=1e-9)
    assert out["longdouble_mantissa_bits"] >= out["float64_mantissa_bits"]
    assert np.isfinite(out["longdouble_gradient_max_difference"])
    assert not out["integration_error_assessed"]


@pytest.mark.parametrize("theta,gradient", [
    ([.5, .5, .5], [0., 0., 0.]),
    ([0., 0., 0.], [4., 3., 2.]),
    ([1., 1., 1.], [-4., -3., -2.]),
    ([0., 1., .5], [4., -3., 0.]),
])
def test_B_kkt_matches_independent_vertex_variational_inequalities(theta, gradient):
    out = canonical_box_kkt(theta, gradient, [0.] * 3, [1.] * 3)
    assert out["passed"] and out["projected_gradient_inf"] == 0
    x, g = np.array(theta), np.array(gradient)
    assert min(g @ (np.array(y) - x) for y in itertools.product([0., 1.], repeat=3)) >= 0


def test_B_variational_violations_and_genuine_fixed_vs_temporary_faces():
    x, g, lo, hi = [0., 0., 0.], [0., 0., -1.], [0.] * 3, [1.] * 3
    full = canonical_box_kkt(x, g, lo, hi)
    assert not full["passed"] and full["gradient_mapping"][2] == -1
    equality = canonical_box_kkt(x, g, lo, hi, genuinely_fixed={"b": 0.})
    assert equality["passed"]
    inconsistent = canonical_box_kkt([0., 0., .1], g, lo, hi, genuinely_fixed={"b": 0.})
    assert not inconsistent["feasible"] and not inconsistent["passed"]
    with pytest.raises(ValueError, match="non-diagonal"):
        canonical_box_kkt(x, g, lo, hi, gradient_step=[[1., .1, 0.], [0., 1., 0.], [0., 0., 1.]])
    with pytest.raises(ValueError, match="identity"):
        canonical_box_kkt(x, g, lo, hi, gradient_step=[10., 10., 10.])


def test_B_near_bound_small_mapping_does_not_snap_or_mask_gradient():
    x = np.array([0., 1e-9, 1e-7])
    out = canonical_box_kkt(x, [0., 10., 10.], [-8., 0., 0.], [5., 6.25, 4.])
    assert out["passed"]
    assert out["mapping"] == pytest.approx([0., 1e-9, 1e-7])
    assert out["active_lower"].tolist() == [False, True, False]
    assert out["exact_zero"].tolist() == [True, False, False]
    assert out["near_zero"].tolist() == [True, True, False]
    assert out["gradient"].tolist() == [0., 10., 10.]
    assert np.array_equal(x, [0., 1e-9, 1e-7])


def test_B_projection_descent_and_lipschitz_inequality():
    h = np.array([[5., 1.], [1., 2.]])
    x = np.array([.8, .2])
    target = np.array([2., -1.])
    gradient = h @ (x - target)
    lipschitz = np.linalg.eigvalsh(h)[-1]
    t = 1 / lipschitz
    y = np.clip(x - t * gradient, 0., 1.)
    d = y - x
    assert gradient @ d <= -d @ d / t + 1e-14
    objective = lambda a: .5 * (a - target) @ h @ (a - target)
    assert objective(y) <= objective(x) - (1 / t - lipschitz / 2) * (d @ d) + 1e-14


def test_G_geometry_uses_whitened_and_free_spectra_without_strong_convexity_claim():
    j = np.diag([1., 1., 1e-6])
    w = np.diag([1., 1., 1e12])
    geometry = whitened_geometry(j, w, active_set=[0, 0, -1], optional_Hessian=np.diag([2., 2., -1.]))
    assert geometry["J"]["condition_number"] == pytest.approx(1e6)
    assert geometry["B"]["condition_number"] == pytest.approx(1.)
    assert geometry["B_free"]["columns"] == 2
    assert geometry["H_GN_eigenvalues"] == pytest.approx([2., 2., 2.])
    assert geometry["H_Q_eigenvalues"][0] == -1
    assert not geometry["strong_convexity_certified"]
    rank_deficient = whitened_geometry(np.ones((5, 3)), np.eye(5))
    assert not rank_deficient["B"]["full_column_rank"]
    assert rank_deficient["B"]["condition_number"] == np.inf
    assert rank_deficient["H_GN_condition_number"] == np.inf


def test_G_schur_step_matches_independent_full_solve_and_profile_curvature():
    h = np.array([[4., 1., 2.], [1., 3., .5], [2., .5, 5.]])
    g = np.array([.2, -.5, 1.])
    out = schur_diagnostic(h, g)
    full = np.linalg.solve(h, -g)
    assert out["status"] == "ok" and out["target_step"] == pytest.approx(full[2], abs=1e-13)
    def profile(b):
        nuisance = np.linalg.solve(h[:2, :2], -(g[:2] + h[:2, 2] * b))
        x = np.r_[nuisance, b]
        return .5 * x @ h @ x + g @ x
    eps = 1e-3
    fd_curvature = (profile(eps) + profile(-eps) - 2 * profile(0.)) / eps ** 2
    assert out["schur_curvature"] == pytest.approx(fd_curvature, abs=1e-10)
    assert schur_diagnostic(h, g, interior=False)["target_step"] is None
    assert schur_diagnostic(np.diag([1., 1., 1e-14]), g)["target_step"] is None
    assert schur_diagnostic(np.diag([1., 0., 1.]), g)["target_step"] is None


@pytest.mark.parametrize("theta", [[.4, .2, .7], [0., 0., 1.]])
def test_G_feasible_hessian_central_and_one_sided_with_nonzero_residual(theta):
    # Q=(x0^2-2)^2 + (x1+1)^2 + (2*x2-3)^2: residual term can make H negative.
    def gradient(x):
        assert np.all(x >= 0.) and np.all(x <= 1.)
        return np.array([4 * x[0] * (x[0] ** 2 - 2), 2 * (x[1] + 1), 4 * (2 * x[2] - 3)])
    out = finite_difference_hessian(theta, gradient, [0.] * 3, [1.] * 3, step=1e-4)
    expected = np.diag([12 * theta[0] ** 2 - 8, 2., 8.])
    assert out["status"] == "ok"
    assert out["hessian"] == pytest.approx(expected, abs=1e-7)
    assert out["antisymmetry_inf"] < 1e-8
    assert not out["strong_convexity_certified"]
    if theta[0] == 0:
        assert out["modes"] == ["forward", "forward", "backward"]


def test_G_parameter_bounds_require_region_constants_and_certified_optimum_gap():
    h = np.array([[4., 1.], [1., 2.]])
    eigen = np.linalg.eigvalsh(h)
    gamma, lipschitz = eigen[0], eigen[-1]
    x, interior_opt = np.array([.3, .7]), np.array([.5, .4])
    g = h @ (x - interior_opt)
    q_gap = .5 * (x - interior_opt) @ h @ (x - interior_opt)
    uncertified = conditional_parameter_error_bounds(g, gamma=gamma)
    assert uncertified["status"] == "not_certified" and uncertified["interior_bound"] is None
    verified = conditional_parameter_error_bounds(g, gamma=gamma, lipschitz=lipschitz,
                    verified_region=True, objective_gap=q_gap, optimum_certified=True)
    assert np.linalg.norm(x - interior_opt) <= verified["interior_bound"]
    assert np.linalg.norm(x - interior_opt) <= verified["objective_gap_bound"] + 1e-14
    # REF is not a certified optimum; an empirical gap does not become a bound.
    ref = conditional_parameter_error_bounds(g, gamma=gamma, verified_region=True, objective_gap=q_gap)
    assert ref["objective_gap_bound"] is None
    bad = conditional_parameter_error_bounds(g, gamma=0., verified_region=True)
    assert bad["status"] == "not_certified"
    # Constrained optimum outside the unconstrained minimizer has nonzero gradient.
    target, x = np.array([-1., 2.]), np.array([.3, .7])
    diagonal = np.array([2., 4.])
    g = diagonal * (x - target)
    mapping = x - np.clip(x - g, 0., 1.)
    bound = conditional_parameter_error_bounds(g, mapping=mapping, gamma=2., lipschitz=4., verified_region=True)
    assert np.linalg.norm(x - [0., 1.]) <= bound["boundary_bound"]
    assert bound["interior_bound"] is None
    no_L = conditional_parameter_error_bounds(g, mapping=mapping, gamma=2., verified_region=True)
    assert no_L["status"] == "not_certified" and no_L["boundary_bound"] is None
    assert no_L["interior_bound"] is None


def test_G_true_saddle_has_valid_first_order_kkt_but_feasible_negative_curvature():
    # Overidentified nonlinear residual: c=0 is stationary but is not a minimum.
    x = np.array([0., .5, .5])
    def objective(t):
        residual = np.array([t[0] ** 2 - 1, t[1] - .5, t[2] - .5, 2.])
        return residual @ residual
    def gradient(t):
        return np.array([4 * t[0] * (t[0] ** 2 - 1), 2 * (t[1] - .5), 2 * (t[2] - .5)])
    first = canonical_box_kkt(x, gradient(x), [-1., 0., 0.], [1., 1., 1.])
    second = finite_difference_hessian(x, gradient, [-1., 0., 0.], [1., 1., 1.])
    assert first["passed"] and first["is_necessary_condition_only"]
    assert second["eigenvalues"][0] == pytest.approx(-4., abs=1e-7)
    assert objective(x + [.1, 0., 0.]) < objective(x)
    assert not first["global_certified"] and not second["strong_convexity_certified"]


@pytest.mark.parametrize("scale", [1e-6, .1, 10.])
def test_H_quadrature_perturbation_identity_and_weighted_bounds(scale):
    rng, w, jh, x = _fixture()
    gh = rng.normal(size=5)
    gl = gh + scale * rng.normal(size=5)
    jl = jh + scale * rng.normal(size=jh.shape)
    out = quadrature_error_propagation(x, gl, jl, gh, jh, w,
                                      theta=[.4, .3, .2], lower=[0.] * 3, upper=[1.] * 3)
    assert out["gradient_identity_max_error"] < 1e-10 * max(1., out["gradient_difference_norm2"])
    assert out["gradient_difference_norm2"] <= out["gradient_norm2_bound"] + 1e-11
    assert out["objective_abs_difference"] <= out["objective_abs_difference_bound"] + 1e-11
    assert out["mapping_difference_norm2"] <= out["mapping_difference_norm2_bound"] + 1e-14
    assert out["mapping_difference_inf"] <= out["mapping_difference_inf_bound"] + 1e-14
    assert not out["ideal_integration_error_certified"]


def test_H_random_paired_displacement_identities_and_all_box_bounds():
    rng = np.random.default_rng(92)
    old, new, truth = [rng.uniform(0., 4., size=100) for _ in range(3)]
    hashes = [f"graph-{i}" for i in range(100)]
    out = paired_displacement_diagnostic(hashes, hashes, old, new, truth)
    assert out["complete_population_identity"] and out["planned"] == 100
    assert out["squared_error_identity_max_error"] < 2e-14
    assert np.all(np.abs(out["absolute_error_change"]) <= out["absolute_error_displacement_bound"] + 1e-14)
    assert abs(out["MAE_change"]) <= out["MAE_displacement_bound"]
    assert abs(out["MSE_change"]) <= out["MSE_displacement_bound"]
    assert np.all(np.abs(out["squared_error_change"]) <= 8 * np.abs(out["delta"]) + 1e-14)
    assert out["MAE_change_full_denominator_interval"] == pytest.approx([out["MAE_change"]] * 2)
    with pytest.raises(ValueError, match="graph hashes"):
        paired_displacement_diagnostic(hashes, hashes[::-1], old, new, truth)
    with pytest.raises(ValueError, match="graph hashes"):
        paired_displacement_diagnostic(["same"] * 100, ["same"] * 100, old, new, truth)


def test_H_missing_sensitivity_keeps_planned_denominator_and_not_subset_bound():
    ids = ["a", "b", "c"]
    old, new, truth = [0., np.nan, 4.], [np.nan, 1., 3.], [0., 1., 1.]
    out = paired_displacement_diagnostic(ids, ids, old, new, truth)
    assert out["planned"] == 3 and out["paired_defined"] == 1
    assert not out["complete_population_identity"]
    assert out["MAE_displacement_bound"] is None and out["MSE_displacement_bound"] is None
    # Enumerate all extremal missing outputs; intervals encompass every completion.
    for old_missing, new_missing in itertools.product((0., 1., 4.), repeat=2):
        eo = np.array([0., old_missing, 4.]) - truth
        en = np.array([new_missing, 1., 3.]) - truth
        mae, mse = np.mean(np.abs(en) - np.abs(eo)), np.mean(en ** 2 - eo ** 2)
        assert out["MAE_change_full_denominator_interval"][0] <= mae <= out["MAE_change_full_denominator_interval"][1]
        assert out["MSE_change_full_denominator_interval"][0] <= mse <= out["MSE_change_full_denominator_interval"][1]


@pytest.mark.parametrize("args", [([1., np.nan], [0., 0.], np.eye(2), np.eye(2)),
                                  ([1., 2.], [0., 0.], np.ones((3, 2)), np.eye(2))])
def test_A_nonfinite_and_shape_inputs_are_rejected(args):
    with pytest.raises(ValueError):
        canonical_objective_gradient(*args)
