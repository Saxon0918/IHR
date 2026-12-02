"""Local moment information checked against independent KKT/block formulas."""
import numpy as np
import pytest

from ihr.stage4_information import nuisance_adjusted_information, moment_information_increment


J = np.array([[1., .2, .3], [.1, 1., -.4], [.3, .1, 2.]])
S = np.array([[4., 1., .5], [1., 3., .2], [.5, .2, 2.]])


def test_just_identified_contrast_is_inverse_jacobian_row_and_weighting_invariant():
    result = nuisance_adjusted_information(J, S, [0, 1], 2)
    expected = np.linalg.inv(J)[2]
    assert result["status"] == "ok"
    assert result["weights"] == pytest.approx(expected, abs=1e-12)
    assert result["estimated_variance"] == pytest.approx(expected @ S @ expected, abs=1e-12)
    assert result["information"] == pytest.approx(1/(expected @ S @ expected))
    for W in (np.eye(3), np.diag([.1, 20., 3.]), np.linalg.inv(S)):
        B = np.linalg.solve(J.T @ W @ J, J.T @ W)
        assert B[2] == pytest.approx(result["weights"], abs=1e-11)
    assert result["target_response"] == pytest.approx(1.)
    assert result["nuisance_response"] == pytest.approx([0., 0.], abs=1e-12)
    assert result["variance_identity_scaled_error"] < 1e-12


def test_overidentified_contrast_matches_independent_constrained_kkt_system():
    rng = np.random.default_rng(713)
    jacobian = rng.normal(size=(6, 3))
    A = rng.normal(size=(6, 6)); covariance = A @ A.T + np.eye(6)
    result = nuisance_adjusted_information(jacobian, covariance, [0, 1], 2)
    K = np.block([[covariance, jacobian], [jacobian.T, np.zeros((3, 3))]])
    expected = np.linalg.solve(K, np.r_[np.zeros(6), 0., 0., 1.])[:6]
    assert result["weights"] == pytest.approx(expected, abs=1e-11)
    assert result["estimated_variance"] == pytest.approx(expected @ covariance @ expected)


def test_moment_units_internal_scaling_and_nuisance_coordinates_preserve_information():
    original = nuisance_adjusted_information(J, S, [0, 1], 2)
    scale = np.array([7., 70., 5.])
    internally_scaled = nuisance_adjusted_information(J, S, [0, 1], 2,
        moment_scales=scale, parameter_scales=[10., .1, 2.])
    assert internally_scaled["information"] == pytest.approx(original["information"], rel=1e-11)
    assert internally_scaled["weights"] == pytest.approx(original["weights"], abs=1e-11)
    changed_units = nuisance_adjusted_information(J*scale[:, None], S*scale[:, None]*scale[None, :], [0, 1], 2)
    assert changed_units["information"] == pytest.approx(original["information"], rel=1e-11)
    assert np.array(changed_units["weights"])*scale == pytest.approx(original["weights"], abs=1e-11)
    nuisance_map = np.array([[2., .3], [.1, .7]])
    transformed = J.copy(); transformed[:, :2] = J[:, :2] @ nuisance_map
    result = nuisance_adjusted_information(transformed, S, [0, 1], 2)
    assert result["weights"] == pytest.approx(original["weights"], abs=1e-11)
    # A physical reparameterization b=2*z gives fourfold information for z.
    transformed = J.copy(); transformed[:, 2] *= 2
    result = nuisance_adjusted_information(transformed, S, [0, 1], 2)
    assert result["information"] == pytest.approx(4*original["information"])
    assert result["estimated_variance"] == pytest.approx(original["estimated_variance"]/4)


def test_known_background_has_no_nuisance_constraint():
    result = nuisance_adjusted_information(J, S, [], 2)
    expected = J[:, 2] @ np.linalg.solve(S, J[:, 2])
    assert result["information"] == pytest.approx(expected)
    assert result["nuisance_response"] == []
    assert result["rank"]["nuisance"] == 0


@pytest.mark.parametrize("covariance", [np.diag([1., 1., 0.]), np.diag([1., 1., -.1])])
def test_ridge_is_separate_working_information_not_repair_of_raw_covariance(covariance):
    result = nuisance_adjusted_information(np.eye(3), covariance, [0, 1], 2,
                                           regularization={"ridge": .2})
    assert result["status"] == "covariance_not_positive_definite"
    assert result["information"] is None and result["weights"] is None
    working = result["working_information"]
    assert working["status"] == "ok" and working["is_true_information"] is False
    assert working["information"] > 0
    assert result["regularization"]["coordinates"] == "standardized moment coordinates"


def test_rank_failure_is_not_hidden_by_regularization_or_tau_column_relabelling():
    target_redundant = J.copy(); target_redundant[:, 2] = target_redundant[:, 0] + 2*target_redundant[:, 1]
    result = nuisance_adjusted_information(target_redundant, S, [0, 1], 2, regularization={"ridge": 1.})
    assert result["status"] == "target_rank_deficient" and result["information"] is None
    assert result["working_information"]["status"] == "target_rank_deficient"
    nuisance_redundant = J.copy(); nuisance_redundant[:, 1] = nuisance_redundant[:, 0]
    assert nuisance_adjusted_information(nuisance_redundant, S, [0, 1], 2)["status"] == "nuisance_rank_deficient"
    tau_zero_column = J.copy(); tau_zero_column[:, 1] = 0
    result = nuisance_adjusted_information(tau_zero_column, S, [0, 1], 2)
    assert result["status"] == "nuisance_rank_deficient"
    assert "one-sided v=tau^2" in result["coordinate_note"]


def test_schur_increment_is_psd_and_equals_direct_augmented_information_matrix():
    response = np.array([.1, .1, 1.])
    cross = np.array([.2, .1, 0.])
    result = moment_information_increment(J, S, response, cross, .5, [0, 1], 2)
    joint_J = np.vstack([J, response])
    joint_S = np.block([[S, cross[:, None]], [cross[None, :], np.array([[.5]])]])
    expected = joint_J.T @ np.linalg.solve(joint_S, joint_J)
    assert result["status"] == "ok"
    assert result["information_matrix_augmented"] == pytest.approx(expected, abs=1e-12)
    assert min(result["increment_eigenvalues"]) >= -1e-12
    assert result["block_identity_scaled_error"] < 1e-12
    assert result["target_variance_reduction"] > 0
    assert 0 < result["target_variance_reduction_fraction"] < 1
    assert result["target_information_gain"] > 0


def test_exactly_duplicated_new_moment_is_redundant_not_independent_information():
    result = moment_information_increment(J, S, J[0], S[:, 0], S[0, 0], [0, 1], 2)
    assert result["status"] == "redundant_new_moment"
    assert np.asarray(result["information_increment"]) == pytest.approx(np.zeros((3, 3)))
    assert result["target_variance_reduction"] == 0
    invalid = moment_information_increment(J, S, J[0]+1., S[:, 0], S[0, 0], [0, 1], 2)
    assert invalid["status"] == "nonpositive_or_unresolved_schur_variance"
    assert invalid["information_increment"] is None


def test_added_statistic_can_identify_target_while_base_remains_undefined():
    base_J = np.array([[1., 0., 1.], [0., 1., 0.], [0., 0., 0.]])
    result = moment_information_increment(base_J, np.eye(3), [0., 0., 1.], np.zeros(3), 1., [0, 1], 2)
    assert result["base"]["status"] == "target_rank_deficient"
    assert result["base"]["information"] is None
    assert result["augmented"]["status"] == "ok"
    assert result["new_target_identification"] is True
    assert result["target_variance_reduction_fraction"] is None


def test_block_formula_invariant_under_internal_moment_and_parameter_scaling():
    args = (J, S, [.1, .1, 1.], [.2, .1, 0.], .5, [0, 1], 2)
    first = moment_information_increment(*args)
    second = moment_information_increment(*args, moment_scales=[7., 70., 5.],
        new_moment_scale=2., parameter_scales=[3., 2., .5])
    assert second["information_increment"] == pytest.approx(np.asarray(first["information_increment"]), abs=1e-11)
    assert second["target_variance_reduction"] == pytest.approx(first["target_variance_reduction"], rel=1e-10)


def test_invalid_shapes_indices_scales_and_covariance_symmetry():
    with pytest.raises(ValueError): nuisance_adjusted_information(J, S, [0, 0], 2)
    with pytest.raises(ValueError): nuisance_adjusted_information(J, S, [0, 1], True)
    with pytest.raises(ValueError): nuisance_adjusted_information(J, S, [0, 1], 2, moment_scales=[0, 1, 1])
    with pytest.raises(ValueError): nuisance_adjusted_information(J, S, [0, 1], 2, regularization={"ridge": -1})
    with pytest.raises(ValueError): nuisance_adjusted_information(J, np.eye(2), [0, 1], 2)
    covariance = S.copy(); covariance[0, 1] += .01
    result = nuisance_adjusted_information(J, covariance, [0, 1], 2)
    assert result["status"] == "covariance_not_symmetric" and result["information"] is None
