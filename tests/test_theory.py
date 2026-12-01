from itertools import combinations, product
from math import comb

import numpy as np
import pytest

from ihr.data import Graph, Hypergraph, all_pairs, pairs_of, project
from ihr.baselines import reconstruct_baseline
from ihr.theory import (uniform_stats, heterogeneous_stats, nested_bound,
                        phase_regions, exact_distribution_summary,
                        oracle_exact_ceiling, oracle_exact_ceiling_given_higher)


@pytest.fixture(scope="module")
def appendix_uniform():
    return exact_distribution_summary(4, .15, {3: .2})


@pytest.fixture(scope="module")
def appendix_heterogeneous():
    rho = dict(zip(all_pairs(4), (.05, .13, .45, .25, .31, .77)))
    pi = dict(zip(combinations(range(4), 3), (.1, .2, .3, .4)))
    return exact_distribution_summary(4, rho, pi), rho, pi


def test_n3_preimages_and_probability_normalization():
    candidates = all_pairs(3) + ((0, 1, 2),)
    full = Graph(3, all_pairs(3))
    count = sum(project(Hypergraph(3, [e for e, b in zip(candidates, bits) if b]))[0] == full
                for bits in product((0, 1), repeat=4))
    assert count == 9
    assert exact_distribution_summary(3, .2, {3: .1})["probability_sum"] == pytest.approx(1)


@pytest.mark.parametrize("higher", [(), ((0, 1, 2),), ((0, 1, 2), (0, 1, 3))])
def test_fixed_higher_binary_preimages_and_unchanged_hidden_prior(higher):
    rho = dict(zip(all_pairs(4), (.05, .13, .45, .25, .31, .77)))
    covered = {a for e in higher for a in pairs_of(e)}
    target = Graph(4, covered | {(2, 3)})
    mass, dyad1, count = 0., dict.fromkeys(all_pairs(4), 0.), 0
    for bits in product((0, 1), repeat=6):
        dyads = {a for a, b in zip(all_pairs(4), bits) if b}
        if project(Hypergraph(4, dyads | set(higher)))[0] == target:
            count += 1
            weight = np.prod([rho[a] if b else 1-rho[a] for a, b in zip(all_pairs(4), bits)])
            mass += weight
            for a in dyads:
                dyad1[a] += weight
    assert count == 2**len(covered)
    for a in covered:
        assert dyad1[a]/mass == pytest.approx(rho[a])


def test_appendix_uniform_exact_values(appendix_uniform):
    expected = {"bayes_risk2": .414590976, "oracle_risk2": .324,
                "bayes_risk3": .1048576, "oracle_risk3_coord": .0856576,
                "bayes_joint_exact": .7008511545, "oracle_exact2": .739557202825}
    for key, value in expected.items():
        assert appendix_uniform[key] == pytest.approx(value, abs=1e-12)
    theoretical = uniform_stats(4, .15, .2)
    for key in ("hidden2", "false3", "oracle_risk2", "oracle_risk3_coord"):
        assert appendix_uniform[key] == pytest.approx(theoretical[key], abs=1e-12)
    assert appendix_uniform["num_states"] == 1024
    assert appendix_uniform["num_graphs_positive"] == 64
    assert appendix_uniform["probability_sum"] == pytest.approx(1, abs=1e-12)
    assert oracle_exact_ceiling(4, .15, {3: .2}) == pytest.approx(appendix_uniform["oracle_exact2"])


def test_appendix_heterogeneous_exact_values(appendix_heterogeneous):
    result, rho, pi = appendix_heterogeneous
    expected = {"bayes_risk2": .859301106651, "oracle_risk2": .6697,
                "bayes_risk3": .234876248, "oracle_risk3_coord": .189064248,
                "bayes_joint_exact": .461092483105, "oracle_exact2": .534245127964}
    for key, value in expected.items():
        assert result[key] == pytest.approx(value, abs=1e-12)
    theoretical = heterogeneous_stats(4, rho, pi)
    for key in ("hidden2", "false3", "oracle_risk2", "oracle_risk3_coord"):
        assert result[key] == pytest.approx(theoretical[key], abs=1e-12)
    assert oracle_exact_ceiling(4, rho, pi) == pytest.approx(result["oracle_exact2"], abs=1e-12)


@pytest.mark.parametrize("p2,p3", [(0, 0), (0, 1), (1, 0), (1, 1), (.7, .4), (.02, .03), (.5, .5)])
def test_oracle_bounds_and_boundary_probabilities(p2, p3):
    actual = exact_distribution_summary(4, p2, {3: p3})
    theoretical = uniform_stats(4, p2, p3)
    assert actual["bayes_risk2"] + 1e-12 >= theoretical["oracle_risk2"]
    assert actual["bayes_risk3"] + 1e-12 >= theoretical["oracle_risk3_coord"]
    assert actual["bayes_joint_exact"] <= actual["oracle_exact2"] + 1e-12
    for key in ("hidden2", "false3", "oracle_risk2", "oracle_risk3_coord"):
        assert actual[key] == pytest.approx(theoretical[key], abs=1e-12)
    hetero = heterogeneous_stats(4, p2, {3: p3})
    assert hetero["false3"] == pytest.approx(theoretical["false3"])
    assert np.isfinite(actual["posterior_inclusion"]).all()


def test_heterogeneous_certain_candidates_and_pure_dyad_trace():
    rho = dict(zip(all_pairs(4), (.05, .13, .45, .25, .31, .77)))
    pi = dict(zip(combinations(range(4), 3), (1, .2, 0, 1)))
    actual = exact_distribution_summary(4, rho, pi)
    formulas = heterogeneous_stats(4, rho, pi)
    for key in ("hidden2", "false3", "oracle_risk2", "oracle_risk3_coord"):
        assert actual[key] == pytest.approx(formulas[key], abs=1e-12)
    matrix = np.zeros((4, 4))
    for (i, j), p in rho.items():
        matrix[i, j] = matrix[j, i] = p
    assert heterogeneous_stats(4, rho, {3: 0})["false3"] == pytest.approx(np.trace(matrix@matrix@matrix)/6)


def test_t8_l4_nested_probability_and_bound():
    p_by_size = {2: .15, 3: .2, 4: .3}
    result = exact_distribution_summary(4, .15, {3: .2, 4: .3}, max_order=4)
    bound2 = nested_bound(4, p_by_size, 2)
    assert bound2["nested_probability"] == pytest.approx(1-(1-.2)**2*(1-.3))
    assert result["oracle_risk2"] == pytest.approx(bound2["oracle_risk_lower"])
    bound3 = nested_bound(4, p_by_size, 3)
    assert bound3["nested_probability"] == pytest.approx(.3)
    assert bound3["oracle_risk_lower"] == pytest.approx(4*.2*.3)
    assert result["bayes_risk3"] >= bound3["oracle_risk_lower"] - 1e-12
    assert nested_bound(4, p_by_size, 4)["nested_probability"] == 0
    assert nested_bound(4, {2: .15, 4: 1}, 2)["nested_probability"] == 1
    # All pairs of any triple are correlated through the one size-4 edge.
    pure4 = exact_distribution_summary(4, 0., {3: 0., 4: .3}, max_order=4)
    assert pure4["false3"] == pytest.approx(4*.3)
    incorrect_independent_pairs = 4*.3**3
    assert pure4["false3"] != pytest.approx(incorrect_independent_pairs)


def test_t5_expected_bound_by_complete_distribution():
    p2, p3 = .15, .2
    candidates = all_pairs(4) + tuple(combinations(range(4), 3))
    risk2 = risk3 = 0.
    for bits in product((0, 1), repeat=10):
        truth = {e for e, present in zip(candidates, bits) if present}
        weight = np.prod([(p2 if len(e) == 2 else p3) if b else (1-p2 if len(e) == 2 else 1-p3)
                          for e, b in zip(candidates, bits)])
        graph = project(Hypergraph(4, truth))[0]
        prediction = reconstruct_baseline(graph, "triangles_residual")
        errors = prediction ^ truth
        risk2 += weight*sum(len(e) == 2 for e in errors)
        risk3 += weight*sum(len(e) == 3 for e in errors)
    formula = uniform_stats(4, p2, p3)
    assert risk2 <= formula["triangles_residual_risk2_upper"] + 1e-12
    assert risk3 == pytest.approx(formula["false3"], abs=1e-12)


def test_phases_numerical_stability_and_ceiling_correlation():
    assert phase_regions(-.4, -.4)["exact_region"] == "sufficient"
    assert phase_regions(.2, .3)["exact_impossible_hidden"]
    assert phase_regions(.2, .3)["near_exact_sufficient_triangles"]
    assert phase_regions(-.3, .3)["exact_critical_hidden"]
    assert phase_regions(-.6, .3)["exact_region"] == "unknown"
    assert not phase_regions(.3, -.6)["near_exact_sufficient_triangles"]
    assert uniform_stats(100, .01, 1e-30)["hidden2"] > 0
    assert uniform_stats(100, 0, 1e-30)["false3"] > 0
    assert heterogeneous_stats(4, 0, {3: 1e-30})["false3"] > 0
    conditional = oracle_exact_ceiling_given_higher(4, [(0, 1, 2), (0, 1, 3)], .15)
    assert conditional == pytest.approx(.85**5)  # five distinct covered pairs.
    assert conditional != pytest.approx(.85**6)
    with pytest.raises(ValueError):
        phase_regions(1, 0)
    with pytest.raises(ValueError):
        uniform_stats(5, -1e-6, .1)
    with pytest.raises(ValueError):
        heterogeneous_stats(4, .1, {4: .1})
    with pytest.raises(ValueError):
        oracle_exact_ceiling(20, .1, {3: .01})
    with pytest.raises(ValueError):
        oracle_exact_ceiling(3000, .1, {3: .01})
    with pytest.raises(ValueError):
        exact_distribution_summary(3000, .1, {3: .01})
