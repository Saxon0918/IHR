from itertools import product
import math

import numpy as np
import pytest
from scipy.stats import binom

from ihr.stage4_s1_strata import (common_kmax, binomial_stratum_weights, sample_tail_count,
    stratified_covariance, covariance_right_derivative, bootstrap_covariance_right_derivative)


def test_exact_weights_and_common_tail_threshold_against_literal_bernoulli_states():
    n, pi, kmax = 4, .2, 1
    weights = np.zeros(5)
    for state in product((0, 1), repeat=4):
        weights[sum(state)] += math.prod(pi if bit else 1-pi for bit in state)
    result = binomial_stratum_weights(n, 3*pi, kmax)
    assert result["fixed_weights"] == pytest.approx(weights[:2])
    assert result["tail_weight"] == pytest.approx(weights[2:].sum())
    assert abs(result["sum_error"]) < 1e-14 and not result["renormalized_truncation"]
    common = common_kmax(100, [0, .03, .15], 1e-6)
    assert max(common["tail_probabilities"]) <= 1e-6
    if common["k_max"]:
        assert binom.sf(common["k_max"]-1, math.comb(100, 3), .15/math.comb(99, 2)) > 1e-6


def test_tail_draws_match_direct_small_conditional_cdf_and_tiny_log_survival():
    for seed in range(20):
        u = 1.-np.random.default_rng(seed).random()
        p, cutoff = .2, 1
        masses = np.array([math.comb(4, k)*p**k*(1-p)**(4-k) for k in range(5)])
        expected = next(k for k in range(cutoff+1, 5) if masses[k+1:].sum() <= u*masses[cutoff+1:].sum())
        assert sample_tail_count(4, .6, cutoff, np.random.default_rng(seed)) == expected
    n, b, cutoff = 100, .03, 80
    M, p = math.comb(n, 3), b/math.comb(n-1, 2)
    assert 1-binom.sf(cutoff, M, p) == 1  # subtraction would erase this tail
    draw = sample_tail_count(n, b, cutoff, np.random.default_rng(19))
    assert draw > cutoff
    with pytest.raises(ValueError, match="zero-weight"):
        sample_tail_count(n, 0, cutoff, np.random.default_rng(19))
    assert binomial_stratum_weights(n, 0, 4)["tail_status"] == "zero_weight_not_applicable"


def micro_layers():
    values = [np.array([[-1., 2.], [2., -1.]]), np.array([[0., -2.], [3., 2.]])]
    probabilities = [np.array([.25, .75]), np.array([.6, .4])]
    means = np.array([p@x for p, x in zip(probabilities, values)])
    covariances = np.array([np.einsum("r,ri,rj->ij", p, x-m, x-m) for p, x, m in zip(probabilities, values, means)])
    return values, probabilities, means, covariances


def test_exact_micro_expectation_of_stratified_and_derivative_bias_corrections():
    values, probabilities, means, covariances = micro_layers()
    weights = np.array([.3, .7]); grand = weights@means
    true_cov = np.einsum("k,kij->ij", weights, covariances)+np.einsum("k,ki,kj->ij", weights, means-grand, means-grand)
    expected_plugin = np.zeros((2, 2)); expected_corrected = expected_plugin.copy()
    expected_derivative = expected_plugin.copy(); expected_dplugin = expected_plugin.copy()
    expected_jcov = expected_plugin.copy()
    true_right = 2*(covariances[1]-covariances[0]+np.outer(means[1]-means[0], means[1]-means[0]))
    for ids in product((0, 1), repeat=4):
        likelihood = math.prod(probabilities[i//2][bit] for i, bit in enumerate(ids))
        samples = [values[0][list(ids[:2])], values[1][list(ids[2:])]]
        mu = np.array([x.mean(0) for x in samples]); cov = np.array([np.cov(x, rowvar=False, ddof=1) for x in samples])
        answer = stratified_covariance(weights, mu, cov, [2, 2])
        expected_plugin += likelihood*answer["plugin"]
        expected_corrected += likelihood*answer["corrected"]
        assert np.linalg.eigvalsh(answer["corrected"]).min() >= -1e-12
        d = covariance_right_derivative(6, *mu, *cov, 2, 2)
        expected_derivative += likelihood*d["corrected"]
        expected_dplugin += likelihood*d["plugin"]
        expected_jcov += likelihood*d["jb_covariance"]
    assert expected_corrected == pytest.approx(true_cov, abs=1e-13)
    assert expected_plugin-true_cov == pytest.approx(np.einsum("k,kij->ij", weights*(1-weights)/2, covariances), abs=1e-13)
    assert expected_derivative == pytest.approx(true_right, abs=1e-13)
    assert expected_dplugin-true_right == pytest.approx(covariances.sum(0), abs=1e-13)
    assert expected_jcov == pytest.approx(2*covariances.sum(0), abs=1e-13)


def test_stratified_mean_sem_and_derivative_sem_have_correct_sampling_units():
    _, _, means, cov = micro_layers()
    result = stratified_covariance([.3, .7], means, cov, [10, 20])
    assert result["mean_covariance"] == pytest.approx(.3**2*cov[0]/10+.7**2*cov[1]/20)
    d = covariance_right_derivative(6, *means, *cov, 10, 20)
    assert d["jb_covariance"] == pytest.approx(4*(cov[0]/10+cov[1]/20))
    assert d["covariance_derivative_sem"] is None
    boot = bootstrap_covariance_right_derivative(6, [[0.], [1.], [2.]], [[2.], [3.], [4.]], np.random.default_rng(11), 19)
    assert boot["sem"].shape == (1, 1) and boot["sem"][0, 0] > 0


def test_zero_weight_group_omission_and_invalid_covariance_are_explicit():
    one = stratified_covariance([1.], [[2.]], [[[3.]]], [10])
    assert one["corrected"][0, 0] == one["plugin"][0, 0] == 3
    with pytest.raises(ValueError): stratified_covariance([.5], [[2.]], [[[3.]]], [10])
    with pytest.raises(ValueError, match="PSD"): stratified_covariance([1.], [[2.]], [[[-3.]]], [10])
    with pytest.raises(ValueError): covariance_right_derivative(6, [0.], [1.], [[1.]], [[1.]], 10, None)


def test_covariance_derivative_negative_direction_is_preserved():
    result = covariance_right_derivative(6, [0.], [0.], [[1.]], [[0.]])
    assert result["plugin"][0, 0] == result["corrected"][0, 0] == -2
    assert result["derivative_is_not_required_to_be_psd"]
