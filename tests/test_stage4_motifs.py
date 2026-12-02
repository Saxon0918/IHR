"""Independent finite U/D/Z edge-pattern checks for Stage-4 motifs."""
from itertools import combinations, product
import math

import numpy as np
import pytest

from ihr.data import all_pairs
from ihr.stage4_motifs import (conditional_absence_probability,
                               conditional_motif_probability, triad_coverage_count)


def latent_graph_distribution(n, rho, pi):
    """Direct independent latent dyad/triple states, with no absence formula."""
    pairs, triples = all_pairs(n), tuple(combinations(range(n), 3))
    probabilities = np.zeros(1 << len(pairs))
    for state in product((0, 1), repeat=len(pairs) + len(triples)):
        weight, observed = 1.0, 0
        for i, (edge, present) in enumerate(zip(pairs, state)):
            p = rho[edge]
            weight *= p if present else 1 - p
            if present:
                observed |= 1 << i
        for triple, present in zip(triples, state[len(pairs):]):
            weight *= pi if present else 1 - pi
            if present:
                for edge in combinations(triple, 2):
                    observed |= 1 << pairs.index(edge)
        probabilities[observed] += weight
    return probabilities


@pytest.mark.parametrize("n", [3, 4, 5, 6])
def test_all_small_coverage_sets_against_literal_triple_union(n):
    pairs = all_pairs(n)
    # n5/6 check all small edge subsets, keeping S0 reference bounded.
    masks = range(1 << len(pairs)) if n <= 4 else (0, 1, 3, 5, 15, (1 << len(pairs)) - 1)
    triples = tuple(combinations(range(n), 3))
    for mask in masks:
        edges = [edge for i, edge in enumerate(pairs) if mask & (1 << i)]
        reference = sum(any(set(edge).issubset(triple) for edge in edges) for triple in triples)
        assert triad_coverage_count(n, edges) == reference
        assert triad_coverage_count(n, [edge[::-1] for edge in edges] + edges) == reference


@pytest.mark.parametrize("pi,kind", [(0, "varying"), (.21, "varying"), (1, "varying"), (.21, "zero"), (0, "one")])
def test_all_n4_edge_patterns_match_full_latent_enumeration(pi, kind):
    n, pairs = 4, all_pairs(4)
    rho = {edge: 0.0 if kind == "zero" else 1.0 if kind == "one" else .08 + .13 * i
           for i, edge in enumerate(pairs)}
    distribution = latent_graph_distribution(n, rho, pi)
    assert distribution.sum() == pytest.approx(1, abs=1e-13)
    for requirements in product((-1, 0, 1), repeat=len(pairs)):
        absent = [edge for edge, mark in zip(pairs, requirements) if mark == 0]
        present = [edge for edge, mark in zip(pairs, requirements) if mark == 1]
        wanted = [code for code in range(len(distribution)) if all(
            mark == -1 or bool(code & (1 << i)) == bool(mark) for i, mark in enumerate(requirements))]
        expected = float(distribution[wanted].sum())
        result = conditional_motif_probability(n, present, absent, rho, pi)
        assert result["probability"] == pytest.approx(expected, abs=1e-12)
        assert result["raw_probability"] == result["probability"]
        if not present:
            absence = conditional_absence_probability(n, absent, rho, pi)
            assert absence["probability"] == pytest.approx(expected, abs=1e-13)


def test_empty_contradictory_zero_support_underflow_and_resource_statuses():
    assert conditional_absence_probability(4, [], 1, 1)["probability"] == 1
    zero = conditional_absence_probability(4, [(0, 1)], .2, 1)
    assert zero["zero_support"] and zero["log_probability"] == -math.inf
    tiny = conditional_absence_probability(1000, [(0, 1)], .5, .9)
    assert tiny["status"] == "underflow" and not tiny["zero_support"]
    assert math.isfinite(tiny["log_probability"])
    impossible = conditional_motif_probability(3, [(0, 1)], [(1, 0)], .4, .3)
    assert impossible["zero_support"] and impossible["probability"] == 0
    limited = conditional_motif_probability(4, all_pairs(4), [], .4, .2, max_terms=4)
    assert limited["status"] == "resource_limit" and limited["probability"] is None
    assert limited["evaluated_terms"] == 0 and limited["requested_terms"] == 64


def test_cancellation_is_exposed_and_not_silently_clipped():
    result = conditional_motif_probability(4, all_pairs(4), [], .001, 0)
    assert result["status"] == "cancellation_warning"
    assert result["cancellation_condition"] > 1e12
    assert result["roundoff_indicator_is_certified_bound"] is False
    assert result["probability"] == result["raw_probability"]
    assert result["absolute_roundoff_indicator"] > 0


@pytest.mark.parametrize("args", [(2, [], .2, .2), (4, [(0, 0)], .2, .2),
                                   (4, [(0, 4)], .2, .2), (4, [], -.1, .2),
                                   (4, [], .2, 1.1)])
def test_invalid_model_or_edge_inputs_raise(args):
    with pytest.raises(ValueError):
        conditional_absence_probability(*args)


def test_unknown_truth_mapping_is_not_a_background_specification():
    with pytest.raises(ValueError, match="missing"):
        conditional_absence_probability(4, [], {"true_rho": .4}, .1)
    with pytest.raises(ValueError):
        conditional_motif_probability(4, [], [], .4, .1, max_terms=True)
