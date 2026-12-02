"""Independent whole-U/D/Z checks of the stage-3 finite identities."""
from itertools import combinations, product
import math

import numpy as np
import pytest
from scipy.special import expit

from ihr.cavity_inference import (
    ExactReferenceLimit, exact_latent_distribution, exact_cavity_reference, validate_exact_case,
)
from ihr.data import Graph, all_pairs, pairs_of


def closed_moments(n, alpha, pi, values, probs):
    """The proposed formulas, checked against independently generated states."""
    h = np.array([sum(p * expit(alpha + u + v) for p, v in zip(probs, values)) for u in values])
    q = 1 - pi
    r1, r2 = 1 - (1 - h) * q ** (n - 2), 1 - (1 - h) * q ** (n - 3)
    triangle = pi + q * sum(pu * pv * pw * math.prod(
        1 - (1 - expit(alpha + x + y)) * q ** (n - 3) for x, y in ((u, v), (u, w), (v, w)))
        for u, pu in zip(values, probs) for v, pv in zip(values, probs) for w, pw in zip(values, probs))
    fourth = 0.0
    if n >= 4:
        r3 = 1 - (1 - h) * q ** (n - 4)
        fourth = (n - 1) * (n - 2) * (n - 3) * np.dot(probs, q ** 3 * r3 ** 3 + 3 * pi * q ** 2 * r3 + 3 * pi ** 2 * q + pi ** 3)
    return np.array([(n - 1) * np.dot(probs, r1),
                     (n - 1) * (n - 2) * np.dot(probs, pi + q * r2 ** 2),
                     math.comb(n - 1, 2) * triangle, fourth])


@pytest.mark.parametrize("n,alpha,pi,values,probs", [
    (3, -2.1, .12, [-.6, .9], [.7, .3]),
    (4, -2.1, .12, [-.6, .9], [.7, .3]),
    (4, -.4, 0, [-1, 1], [.5, .5]),
    (4, .3, .6, [-.6, .9], [.7, .3]),
    (3, -.8, 0, [0], [1]),
    (4, -.8, .2, [0], [1]),
])
def test_full_latent_mass_and_star_triangle_moments(n, alpha, pi, values, probs):
    d = exact_latent_distribution(n, alpha, pi, values, probs)
    assert d.joint_weights.sum() == pytest.approx(1, abs=1e-13)
    assert d.graph_probabilities.sum() == pytest.approx(1, abs=1e-13)
    assert d.population_moments == pytest.approx(closed_moments(n, alpha, pi, values, probs), abs=2e-13)
    assert len(d.graphs) == 2 ** math.comb(n, 2)
    assert d.joint_weights.shape == (len(values) ** n, 2 ** (math.comb(n, 2) + math.comb(n, 3)))
    assert d.diagnostics["component_factorization"] is False


@pytest.mark.parametrize("alpha,pi,values,probs", [
    (-2.1, .12, [-.6, .9], [.7, .3]), (-.4, 0, [-1, 1], [.5, .5]),
    (-math.inf, .2, [0], [1]), (math.inf, .2, [0], [1]),
    (-math.inf, 0, [0], [1]), (0, 1, [0], [1]),
])
def test_all_supported_four_node_graphs_match_cavity_rb_and_integral_conditionals(alpha, pi, values, probs):
    report = validate_exact_case(4, alpha, pi, values, probs)
    assert report["status"] == "passed"
    assert report["max_cavity_error"] < 1e-12
    assert report["max_rb_error"] < 1e-12
    assert report["max_conditional_error"] < 1e-12
    assert report["positive_probability_graphs"] >= 1


def test_internal_pairs_are_unobserved_in_cavity_not_observed_absent():
    alpha, pi = math.log(.3 / .7), .1
    graph = Graph(3, all_pairs(3))
    result = exact_cavity_reference(graph, alpha, pi, [0], [1])
    edge = (0, 1, 2)
    assert result["cavity_q"][edge] == pytest.approx(.3 ** 3)
    assert result["direct_marginals"][edge] == pytest.approx(pi / (pi + (1 - pi) * .3 ** 3))
    assert 0 < result["direct_marginals"][edge] < 1


def test_other_triples_still_cover_internal_pairs_when_background_is_zero():
    pi = .25
    result = exact_cavity_reference(Graph(4, all_pairs(4)), -math.inf, pi, [0], [1])
    edge = (0, 1, 2)
    # Outside the candidate is a three-spoke star. With no dyads, >=2 of
    # the other three triples generate it; all three are needed inside.
    q = pi / (3 - 2 * pi)
    assert result["cavity_q"][edge] == pytest.approx(q)
    assert result["rao_blackwell_q"][edge] == pytest.approx(q)
    assert result["direct_marginals"][edge] == pytest.approx(pi / (pi + (1 - pi) * q))
    records = [r for r in result["conditional_records"] if not r["new_pairs"]]
    assert records
    assert max(r["empty_U_prior_error"] for r in records) < 1e-14


def test_random_effect_integral_is_not_product_of_mean_backgrounds():
    d = exact_latent_distribution(3, -1.7, .1, [-1, 1], [.5, .5])
    result = exact_cavity_reference(Graph(3, all_pairs(3)), -1.7, .1, [-1, 1], [.5, .5], distribution=d)
    expected_product = float(d.effect_probabilities @ np.prod(d.rho_by_effect, axis=1))
    product_of_means = float(np.prod(d.effect_probabilities @ d.rho_by_effect))
    assert result["cavity_q"][(0, 1, 2)] == pytest.approx(expected_product)
    assert abs(expected_product - product_of_means) > .001


def test_hidden_dyads_remain_in_the_joint_state_space():
    rho, pi = .3, .2
    d = exact_latent_distribution(3, math.log(rho / (1 - rho)), pi, [0], [1])
    selected = d.higher_states[:, 0] == 1
    assert d.probabilities[selected].sum() == pytest.approx(pi)
    for i in range(3):
        conditional = d.probabilities[selected & (d.dyad_states[:, i] == 1)].sum() / d.probabilities[selected].sum()
        assert conditional == pytest.approx(rho)


def test_pure_dyad_shared_node_covariance_matches_var_h():
    values, probs = np.array([-1.0, 1.0]), np.array([.4, .6])
    d = exact_latent_distribution(3, -1.2, 0, values, probs)
    i, j = d.pairs.index((0, 1)), d.pairs.index((0, 2))
    joint = d.probabilities @ (d.observations[:, i] * d.observations[:, j])
    m1, m2 = d.probabilities @ d.observations[:, i], d.probabilities @ d.observations[:, j]
    h = expit(-1.2 + values[:, None] + values[None, :]) @ probs
    assert joint - m1 * m2 == pytest.approx(probs @ h ** 2 - (probs @ h) ** 2)


def test_log_reference_handles_extreme_positive_probability_without_a_floor():
    graph = Graph(3, all_pairs(3))
    result = exact_cavity_reference(graph, -1000, 0, [0], [1])
    assert result["log_evidence"] == pytest.approx(-3000)
    assert result["direct_marginals"][(0, 1, 2)] == 0
    with pytest.raises(ValueError, match="zero probability"):
        exact_cavity_reference(graph, -math.inf, 0, [0], [1])


def test_resource_and_information_boundaries_are_explicit():
    with pytest.raises(ExactReferenceLimit):
        exact_latent_distribution(1000, 0, .1, [0], [1])
    with pytest.raises(ExactReferenceLimit):
        exact_latent_distribution(5, 0, .1, [-1, 1], [.5, .5], {"max_n": 5})
    with pytest.raises(ExactReferenceLimit):
        exact_latent_distribution(4, 0, .1, [-1, 1], [.5, .5], {"memory_cap_mb": .001})
    with pytest.raises(ValueError, match="public"):
        exact_latent_distribution(4, 0, .1, [0], [1], {"truth": object()})
    d = exact_latent_distribution(3, 0, .1, [0], [1])
    with pytest.raises(ValueError, match="different fixed parameters"):
        exact_cavity_reference(Graph(3, ()), 0, .2, [0], [1], distribution=d)
    with pytest.raises(ValueError):
        exact_latent_distribution(3, 0, .1, [-1, 1], [.5, .4])
