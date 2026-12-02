from itertools import combinations
import math

import numpy as np
import pytest

from ihr.data import Graph, Hypergraph, all_pairs, project
from ihr.stage4_s1_scores import (complete_b_information, complete_b_variance, complete_b_score,
    null_score_given_rho, conditional_null_score_variance, null_score_upper_log,
    forced_insertion_pair, forced_insertion_difference)


def test_complete_score_and_information_against_direct_bernoulli_count_law():
    n, pi = 4, .2
    M, K = math.comb(n, 3), math.comb(n-1, 2)
    probabilities = np.array([math.comb(M, k)*pi**k*(1-pi)**(M-k) for k in range(M+1)])
    scores = np.array([complete_b_score(n, pi*K, k) for k in range(M+1)])
    assert probabilities@scores == pytest.approx(0, abs=1e-14)
    assert probabilities@(scores*scores) == pytest.approx(complete_b_information(n, pi*K))
    B = 3*np.arange(M+1)/n
    assert probabilities@((B-pi*K)**2) == pytest.approx(complete_b_variance(n, pi*K))


@pytest.mark.parametrize("n,b", [(2, .1), (4, 0), (4, 3), (4, -.1), (4, math.nan), (4, True)])
def test_complete_score_rejects_boundaries_or_illegal_intensities(n, b):
    for function in (complete_b_information, complete_b_variance):
        with pytest.raises(ValueError): function(n, b)


def test_null_fixed_score_and_variance_direct_clique_distribution_derivative():
    n, pairs, K = 4, all_pairs(4), 3
    rho = {edge: .1+.11*j for j, edge in enumerate(pairs)}
    graphs = [Graph(n, [a for i, a in enumerate(pairs) if code & (1 << i)]) for code in range(64)]
    base = np.array([math.prod(rho[a] if a in g.edges else 1-rho[a] for a in pairs) for g in graphs])
    derivative = np.zeros(64)
    for e in combinations(range(n), 3):
        inserted = np.zeros(64)
        mask = sum(1 << pairs.index(a) for a in combinations(e, 2))
        for code, weight in enumerate(base): inserted[code | mask] += weight
        derivative += (inserted-base)/K
    scores = np.array([null_score_given_rho(g, rho) for g in graphs])
    assert scores == pytest.approx(derivative/base, abs=1e-11)
    assert base@scores == pytest.approx(0, abs=1e-13)
    assert base@(scores*scores) == pytest.approx(conditional_null_score_variance(n, rho), rel=1e-13)


def test_gaussian_bound_uniform_reduction_and_log_overflow_protection():
    n, alpha = 6, -2.3
    rho = 1/(1+math.exp(-alpha))
    assert math.exp(null_score_upper_log(n, alpha, 0)) == pytest.approx(conditional_null_score_variance(n, rho))
    assert math.isfinite(null_score_upper_log(300, -1000, 1.5))
    assert null_score_upper_log(300, -1000, 1.5) > math.log(np.finfo(float).max)
    assert null_score_upper_log(300, 1000, 1.5) < -900
    for alpha in (-math.inf, math.inf, math.nan):
        with pytest.raises(ValueError): null_score_upper_log(3, alpha, .2)


def test_inverse_probability_boundaries_are_not_epsilon_repaired():
    for rho in (0, 1, -.1):
        with pytest.raises(ValueError): null_score_given_rho(Graph(3, []), rho)
        with pytest.raises(ValueError): conditional_null_score_variance(3, rho)
    assert null_score_given_rho(Graph(3, []), 1e-300) == -1
    diagnostic = null_score_given_rho(Graph(3, all_pairs(3)), 1e-300, return_diagnostics=True)
    assert diagnostic["status"] == "overflow_warning" and diagnostic["log_abs_score"] > 2000


def test_forced_insertion_keeps_hidden_dyads_and_other_triple_coverage():
    dyads = Graph(4, [(0, 1), (0, 2)])
    triples = Hypergraph(4, [(0, 1, 2), (0, 1, 3)])
    minus, plus = forced_insertion_pair(dyads, triples, (2, 0, 1))
    assert minus.edges == frozenset([(0, 1), (0, 2), (0, 3), (1, 3)])
    assert plus == project(Hypergraph(4, dyads.edges | triples.edges))[0]
    result = forced_insertion_difference(dyads, triples, (0, 1, 2), lambda g: len(g.edges))
    assert result["difference"] == 1 and result["derivative_contribution"] == pytest.approx(4/3)
    with pytest.raises(ValueError): forced_insertion_pair(dyads, Hypergraph(4, [(0, 1)]), (0, 1, 2))


@pytest.mark.parametrize("n", [3, 4])
def test_all_small_latent_states_forced_pair_matches_literal_projection(n):
    pairs, triples = all_pairs(n), tuple(combinations(range(n), 3))
    for dcode in range(1 << len(pairs)):
        dyads = Graph(n, [a for j, a in enumerate(pairs) if dcode & (1 << j)])
        for zcode in range(1 << len(triples)):
            selected = [e for j, e in enumerate(triples) if zcode & (1 << j)]
            latent = Hypergraph(n, selected)
            for candidate in triples:
                expected = set(dyads.edges)
                for e in selected:
                    if e != candidate:
                        expected.update(combinations(e, 2))
                minus, plus = forced_insertion_pair(dyads, latent, candidate)
                assert minus.edges == frozenset(expected)
                assert plus.edges == frozenset(expected | set(combinations(candidate, 2)))
