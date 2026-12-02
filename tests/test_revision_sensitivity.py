"""Independent latent-state checks of E1--E4 and support boundaries."""
from itertools import combinations, product
import math

import numpy as np
import pytest
from scipy.special import expit

from ihr.data import Graph, all_pairs, pairs_of
from ihr.parameter_sensitivity import (
    conditional_log_odds, conditional_perturbation, exact_posterior_reference,
    exact_posterior_sensitivity, posterior_max_probability, posterior_sensitivity_bound,
)


def brute_latent_distribution(n, rho, pi):
    pairs = all_pairs(n)
    triples = tuple(combinations(range(n), 3))
    graphs = {}
    for bits in product((0, 1), repeat=len(pairs) + len(triples)):
        weight = math.prod((rho[e] if len(e) == 2 else pi[e]) if bit else 1 - (rho[e] if len(e) == 2 else pi[e])
                           for e, bit in zip(pairs + triples, bits))
        if not weight:
            continue
        observed = frozenset(a for e, bit in zip(pairs + triples, bits) if bit for a in pairs_of(e))
        selected = frozenset(e for e, bit in zip(triples, bits[len(pairs):]) if bit)
        states = graphs.setdefault(observed, {})
        states[selected] = states.get(selected, 0.0) + weight
    return graphs


@pytest.mark.parametrize("boundary", [False, True])
def test_reference_matches_full_dyad_and_triple_enumeration(boundary):
    rho = dict(zip(all_pairs(4), [0, .13, .45, .25, .31, 1] if boundary else [.05, .13, .45, .25, .31, .77]))
    pi = dict(zip(combinations(range(4), 3), [0, .2, .3, 1] if boundary else [.1, .2, .3, .4]))
    for observed, latent in brute_latent_distribution(4, rho, pi).items():
        reference = exact_posterior_reference(Graph(4, observed), rho, pi)
        mass = sum(latent.values())
        assert math.exp(reference.log_evidence) == pytest.approx(mass, abs=1e-13)
        for e in reference.candidates:
            expected = sum(weight for state, weight in latent.items() if e in state) / mass
            assert reference.marginal_prob[e] == pytest.approx(expected, abs=1e-13)
            assert reference.marginal_prob[e] <= posterior_max_probability(e, rho, pi) + 1e-13
        for state, actual in zip(reference.joint_states, reference.probabilities):
            selected = frozenset(e for e, bit in zip(reference.candidates, state) if bit)
            assert actual == pytest.approx(latent.get(selected, 0) / mass, abs=1e-13)


def test_conditional_error_uses_uncovered_pairs_and_changed_prior():
    edge, other = (0, 1, 2), ((0, 1, 3),)
    fit = conditional_perturbation(edge, other, .1, .14, .03, .04)
    expected = math.log(.04 / .96) - math.log(.03 / .97) - 2 * math.log(1.4)
    assert len(fit["new_pairs"]) == 2
    assert fit["estimated_log_odds"] - fit["baseline_log_odds"] == pytest.approx(expected)
    assert fit["log_odds_change"] == pytest.approx(expected)
    assert fit["probability_difference"] <= fit["probability_difference_bound"] + 1e-14
    assert conditional_log_odds(edge, (), .1, .03) == pytest.approx(math.log(.03 / .97) - 3 * math.log(.1))


def test_actual_tv_and_marginal_changes_obey_exact_and_coarse_bounds():
    graph = Graph(4, all_pairs(4))
    result = exact_posterior_sensitivity(graph, .1, .14, .03, .04)
    assert result["tv_actual"] <= result["tv_bound"] + 1e-14
    assert max(result["marginal_changes"].values()) <= result["tv_actual"] + 1e-14
    assert result["oscillation"] <= result["coarse_oscillation_bound"] + 1e-14
    coarse = posterior_sensitivity_bound(result["baseline"].candidates, .1, .14, .03, .04, exact_max_candidates=0)
    assert coarse["oscillation"] is None and coarse["tv_bound"] >= result["tv_bound"] - 1e-14


def test_two_point_posterior_attains_sharp_tanh_bound():
    radius = 2.3
    result = exact_posterior_sensitivity(Graph(3, all_pairs(3)), 1, 1, expit(-radius / 2), expit(radius / 2))
    assert result["oscillation"] == pytest.approx(radius)
    assert result["tv_actual"] == pytest.approx(math.tanh(radius / 4))
    assert result["tv_actual"] == pytest.approx(result["tv_bound"])


def test_one_node_overlap_is_independent_and_local_perturbations_cancel():
    candidates = ((0, 1, 2), (0, 3, 4))
    graph = Graph(5, {a for e in candidates for a in pairs_of(e)})
    rho = dict.fromkeys(all_pairs(5), .1)
    changed_rho = rho | {a: .23 for a in pairs_of(candidates[1])}
    pi = {3: .01, candidates[0]: .025, candidates[1]: .06}
    changed_pi = pi | {candidates[1]: .12}
    result = exact_posterior_sensitivity(graph, rho, changed_rho, pi, changed_pi)
    assert len(result["components"]) == 2
    assert result["components"][0]["tv_bound"] == 0
    assert result["marginal_changes"][candidates[0]] < 1e-14
    assert result["marginal_changes"][candidates[1]] > .01
    for component in result["components"]:
        for e in component["candidates"]:
            assert result["marginal_changes"][e] <= component["tv_bound"] + 1e-14


def test_support_changes_are_explicit_and_impossible_observation_raises():
    edge = (0, 1, 2)
    assert posterior_max_probability(edge, 0, 0) == 0
    assert posterior_max_probability(edge, 0, .1) == 1
    assert posterior_max_probability(edge, .05, 1 / 4851) == pytest.approx(.6225680933852139)
    for args in [(0, .1, .1, .1), (.1, .2, 0, .1), (.1, .2, .1, 1)]:
        with pytest.raises(ValueError):
            posterior_sensitivity_bound((edge,), *args)
    with pytest.raises(ValueError, match="zero probability"):
        exact_posterior_reference(Graph(3, {(0, 1)}), 0, 0)
    with pytest.raises(ValueError):
        conditional_log_odds(edge, (edge,), .1, .1)
