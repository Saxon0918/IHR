import numpy as np
import pytest
from scipy.optimize import lsq_linear

from ihr.stage4_s2_math import (fixed_weight_linear_map, gmm_optimality_identity,
    covariance_mismatch_diagnostic, box_kkt_diagnostic,
    solve_local_constrained_quadratic, exact_error_decomposition)


def _algebra_fixture():
    rng = np.random.default_rng(147)
    j = rng.normal(size=(6, 3))
    x = rng.normal(size=(6, 6))
    sigma = x @ x.T + np.eye(6)
    y = rng.normal(size=(6, 6))
    w = y @ y.T + .5 * np.eye(6)
    return j, sigma, w


def test_fixed_weight_unit_response_optimality_and_square_invariance():
    j, sigma, w = _algebra_fixture()
    out = gmm_optimality_identity(j, w, sigma)
    assert out["status"] == "ok"
    assert out["identity_max_error"] < 1e-12
    assert out["remainder_min_eigenvalue"] >= -1e-12
    assert np.linalg.eigvalsh(out["variance_difference"]).min() > -1e-12
    assert out["A"] @ j == pytest.approx(np.eye(3), abs=1e-12)
    square = j[:3]
    first = fixed_weight_linear_map(square, np.eye(3))
    second = fixed_weight_linear_map(square, w[:3, :3])
    assert first["A"] == pytest.approx(np.linalg.inv(square), abs=1e-11)
    assert first["A"] == pytest.approx(second["A"], abs=1e-11)


def test_rank_and_covariance_failures_are_not_silently_inverted():
    j = np.array([[1., 1., 0.], [2., 2., 1.], [3., 3., 2.], [1., 1., 3.]])
    assert fixed_weight_linear_map(j, np.eye(4))["status"] == "rank_deficient"
    with pytest.raises(ValueError, match="positive definite"):
        fixed_weight_linear_map(j, np.diag([1., 1., 1., -1.]))
    with pytest.raises(ValueError, match="symmetric"):
        fixed_weight_linear_map(j, np.triu(np.ones((4, 4))))


def test_generalized_mismatch_bound_including_unavailable_epsilon_bound():
    j, sigma, _ = _algebra_fixture()
    # Deliberately distorted covariance: a useful nonoptimal fixed contrast.
    working = np.diag(np.diag(sigma))
    out = covariance_mismatch_diagnostic(j, working, sigma)
    assert out["status"] == "ok"
    assert 1 - 1e-12 <= out["variance_ratio"] <= out["general_bound"] + 1e-12
    assert out["target_weight"] @ j == pytest.approx([0., 0., 1.], abs=1e-12)
    huge = covariance_mismatch_diagnostic(j, 3 * sigma, sigma)
    assert huge["epsilon"] == pytest.approx(2.)
    assert not huge["epsilon_bound_available"] and huge["epsilon_bound"] is None
    assert huge["variance_ratio"] == pytest.approx(1.)
    small = covariance_mismatch_diagnostic(j, 1.1 * sigma, sigma)
    assert small["epsilon_bound_available"]
    assert small["epsilon_bound"] == pytest.approx(1.1 / .9)


def test_full_metric_single_boundary_moves_nuisance_parameters():
    h = np.array([[2., .1, 1.], [.1, 3., .5], [1., .5, 2.]])
    j, d0 = np.linalg.cholesky(h).T, np.array([.2, .3, -1.])
    out = solve_local_constrained_quadratic(j, np.eye(3), j @ d0,
                                           {"kind": "cone", "active_lower": [2]})
    eb = np.eye(3)[2]
    inv_eb = np.linalg.solve(h, eb)
    expected = d0 - inv_eb * d0[2] / inv_eb[2]
    assert out["status"] == "ok" and out["global_certified"]
    assert out["solution"] == pytest.approx(expected, abs=1e-12)
    assert out["solution"][:2] != pytest.approx(d0[:2])
    assert out["solution"][2] == 0
    assert out["kkt"]["status"] == "ok"


@pytest.mark.parametrize("lower,upper", [([-1., 0., 0.], [.1, 1., 2.]),
                                         ([-2., -.5, -1.], [1., .2, .1])])
def test_joint_box_active_set_matches_independent_bounded_least_squares(lower, upper):
    j, _, w = _algebra_fixture()
    epsilon = np.array([.2, -3., 2., 1., -.4, 4.])
    out = solve_local_constrained_quadratic(j, w, epsilon, lower=lower, upper=upper)
    root = np.linalg.cholesky(w).T
    reference = lsq_linear(root @ j, root @ epsilon, bounds=(lower, upper), tol=1e-13)
    assert out["solution"] == pytest.approx(reference.x, abs=1e-9)
    assert out["objective"] == pytest.approx(np.linalg.norm(root @ (epsilon - j @ reference.x)) ** 2)
    assert out["kkt"]["status"] == "ok"


def test_equality_faces_and_rank_failure():
    out = solve_local_constrained_quadratic(np.eye(3), np.eye(3), [1., -3., 4.],
                                           lower=[0., 0., 2.], upper=[1., 2., 2.])
    assert out["solution"] == pytest.approx([1., 0., 2.])
    assert out["kkt"]["status"] == "ok"
    bad = solve_local_constrained_quadratic(np.ones((4, 3)), np.eye(4), np.zeros(4))
    assert bad["status"] == "rank_deficient" and bad["solution"] is None


def test_kkt_signs_scaling_and_diagonal_requirement():
    theta, lower, upper = [0., 1., .3], [0., 0., 0.], [1., 1., 1.]
    good = box_kkt_diagnostic(theta, [2., -3., 0.], lower, upper)
    assert good["status"] == "ok"
    bad = box_kkt_diagnostic(theta, [-2., 3., .1], lower, upper)
    assert bad["status"] == "kkt_not_satisfied"
    assert bad["sign_violation"] == pytest.approx([2., 3., .1])
    scaled = box_kkt_diagnostic(theta, [-20., 30., 1.], lower, upper, objective_scale=10.)
    assert scaled["gradient_mapping"] == pytest.approx(bad["gradient_mapping"])
    with pytest.raises(ValueError, match="positive diagonal"):
        box_kkt_diagnostic(theta, [1., 1., 1.], lower, upper,
                           gradient_step=[[1., .2, 0.], [0., 1., 0.], [0., 0., 1.]])


def test_general_p_exact_error_decomposition_retains_cross_terms():
    j, _, w = _algebra_fixture()
    truth, estimate = np.array([.3, .2, .1]), np.array([.6, .7, .4])
    g0 = np.array([.2, 1., -.1, .5, 2., -.3])
    delta = estimate - truth
    # Arbitrary nonzero curvature and fit residual: no optimum is needed.
    gh = g0 + j @ delta + np.array([.1, -.2, .5, -.1, .04, .3])
    x = gh + np.array([-.4, .2, -.1, 0., .3, -.2])
    out = exact_error_decomposition(truth, estimate, x, g0, gh, j, w)
    assert out["status"] == "ok" and out["identity_max_error"] < 1e-12
    assert out["reconstructed_delta"] == pytest.approx(delta, abs=1e-12)
    assert out["reconstructed_squared_error"] == pytest.approx(delta ** 2, abs=1e-12)
    assert np.max(np.abs(out["cross_terms"])) > .001
    assert not out["independence_assumed"]
    closure = exact_error_decomposition([-np.inf, 0., 0.], estimate, x, g0, gh, j, w)
    assert closure["status"] == "undefined_infinite_parameter"
