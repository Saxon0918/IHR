"""Labelled-degree uniformity, conservative ties and certified MC ranks."""
from itertools import product
import math

import numpy as np
import pytest
from scipy.special import expit

from ihr.conditional_null import ConditionalNullLimit, conditional_null_test, exact_degree_distribution
from ihr.data import Graph, all_pairs


def degrees(graph):
    return tuple(sum(i in edge for edge in graph.edges) for i in range(graph.n))


def test_exact_labelled_pool_and_triangle_tail():
    graph = Graph(5, {(0, 1), (0, 2), (1, 2), (3, 4)})
    pool = exact_degree_distribution(graph)
    assert len(pool.graphs) == 7  # triangle+edge and six labelled paths
    assert all(degrees(g) == (2, 2, 2, 1, 1) for g in pool.graphs)
    assert sorted(pool.triangle_counts.tolist()) == [0] * 6 + [1]
    result = conditional_null_test(graph)
    assert result["p_value"] == pytest.approx(1 / 7)
    assert result["ties"] == "greater_than_or_equal_conservative"
    assert result["higher_order_truth_inferred_from_rejection"] is False


def test_every_beta_parameter_and_effect_mixture_is_uniform_given_degrees():
    graph = Graph(5, {(0, 1), (0, 2), (1, 2), (3, 4)})
    pool, pairs = exact_degree_distribution(graph), all_pairs(5)
    mixture_weights = np.zeros(len(pool.graphs))
    for bits in product((0, 1), repeat=5):
        u = np.array([-.8, .9])[list(bits)]
        p = expit(-.5 + np.array([u[i] + u[j] for i, j in pairs]))
        weights = np.array([math.prod(q if a in g.edges else 1 - q for a, q in zip(pairs, p)) for g in pool.graphs])
        assert weights / weights.sum() == pytest.approx([1 / 7] * 7, abs=1e-14)
        mixture_weights += math.prod(.7 if bit else .3 for bit in bits) * weights
    assert mixture_weights / mixture_weights.sum() == pytest.approx([1 / 7] * 7, abs=1e-14)


def test_conditional_p_values_are_superuniform_with_ties():
    graph = Graph(5, {(0, 1), (0, 2), (1, 2), (3, 4)})
    pool = exact_degree_distribution(graph)
    ps = np.array([conditional_null_test(g)["p_value"] for g in pool.graphs])
    for threshold in (.01, .05, .1, 1 / 7, .5, 1):
        assert np.mean(ps <= threshold) <= threshold + 1e-14
    assert set(ps) == {1 / 7, 1.0}


def test_degree_labels_are_not_sorted_away():
    graph = Graph(5, {(0, 1), (0, 2), (1, 2), (3, 4)})
    permutation = {0: 3, 3: 0, 1: 1, 2: 2, 4: 4}
    other = Graph(5, {tuple(sorted(permutation[i] for i in a)) for a in graph.edges})
    assert sorted(degrees(graph)) == sorted(degrees(other))
    assert degrees(graph) != degrees(other)
    pool = exact_degree_distribution(graph)
    assert other not in pool.graphs


def test_iid_uniform_mc_uses_plus_one_rank_and_explicit_generator():
    graph = Graph(5, {(0, 1), (0, 2), (1, 2), (3, 4)})
    config = {"method": "iid_uniform_mc", "mc_samples": 31}
    first = conditional_null_test(graph, config, np.random.default_rng(2031))
    second = conditional_null_test(graph, config, np.random.default_rng(2031))
    assert first == second or first["sampled_pool_indices"] == second["sampled_pool_indices"]
    pool = exact_degree_distribution(graph)
    values = pool.triangle_counts[first["sampled_pool_indices"]]
    assert first["p_value"] == pytest.approx((1 + np.sum(values >= 1)) / 32)
    assert first["p_value"] > 0
    assert first["sampling"] == "independent_uniform_with_replacement_from_complete_pool"
    with pytest.raises(TypeError, match="explicit"):
        conditional_null_test(graph, config)


@pytest.mark.parametrize("n", [0, 1, 3, 4])
def test_empty_graphs_and_fixed_statistics_have_p_one(n):
    result = conditional_null_test(Graph(n, ()))
    assert result["pool_size"] == 1 and result["p_value"] == 1
    assert result["degree_sequence"] == (0,) * n


def test_resource_unsupported_mcmc_and_truth_inputs_fail_explicitly():
    with pytest.raises(ConditionalNullLimit):
        exact_degree_distribution(Graph(1000, ()))
    with pytest.raises(ConditionalNullLimit):
        exact_degree_distribution(Graph(6, ()), {"max_graphs": 100})
    with pytest.raises(ValueError, match="swaps"):
        conditional_null_test(Graph(4, ()), {"method": "edge_swaps"})
    with pytest.raises(ValueError, match="public"):
        conditional_null_test(Graph(4, ()), {"true_hyperedges": []})
