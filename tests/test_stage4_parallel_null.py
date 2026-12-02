"""Exact labelled pools, independent proposal/rank references, branch audits."""
from itertools import combinations, product
import math

import numpy as np
import pytest

from ihr.data import Graph
from ihr.stage4_parallel_null import (ParallelNullLimit, exact_parallel_rejection_probability,
    exact_transition_matrix, parallel_conditional_test, switch_step, triangle_count, clear_transition_cache)


def degree_sequence(graph):
    return tuple(sum(i in edge for edge in graph.edges) for i in range(graph.n))


def independent_kernel(pool):
    """Direct independent four-vertex rematching reference, counting rejection."""
    matrix = np.zeros((len(pool), len(pool)))
    lookup = {graph.edges: i for i, graph in enumerate(pool)}
    for i, graph in enumerate(pool):
        if len(graph.edges) < 2:
            matrix[i, i] = 1
            continue
        matrix[i, i] = .5
        for removed in combinations(graph.edges, 2):
            vertices = sorted(set().union(*map(set, removed)))
            if len(vertices) < 4:
                matrix[i, i] += .5 / math.comb(len(graph.edges), 2)
                continue
            a, b, c, d = vertices
            matchings = ({(a, b), (c, d)}, {(a, c), (b, d)}, {(a, d), (b, c)})
            for added in matchings:
                if added == set(removed):
                    continue
                residual = graph.edges - set(removed)
                target = graph.edges if residual & added else residual | added
                matrix[i, lookup[frozenset(target)]] += .25 / math.comb(len(graph.edges), 2)
    return matrix


@pytest.mark.parametrize("graph", [Graph(0, []), Graph(4, [(0, 1)]),
    Graph(4, [(0, 1), (2, 3)]),
    Graph(5, [(0, 1), (1, 2), (0, 2), (3, 4)]),
    Graph(6, [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)]),
    Graph(6, combinations(range(6), 2))])
def test_kernel_matches_independent_proposals_and_detailed_balance(graph):
    exact = exact_transition_matrix(graph)
    expected = independent_kernel(exact.graphs)
    assert exact.matrix == pytest.approx(expected, abs=1e-14)
    assert exact.matrix.sum(axis=1) == pytest.approx(np.ones(len(exact.graphs)), abs=1e-14)
    assert exact.matrix == pytest.approx(exact.matrix.T, abs=1e-14)
    assert exact.matrix.mean(axis=0) == pytest.approx(np.full(len(exact.graphs), 1 / len(exact.graphs)))
    assert all(degree_sequence(g) == degree_sequence(graph) for g in exact.graphs)
    for length in (0, 1, 3):
        powered = np.linalg.matrix_power(exact.matrix, length)
        assert powered == pytest.approx(powered.T, abs=1e-14)
    assert not exact.matrix.flags.writeable
    assert exact.diagnostics["all_proposals_counted"]


def test_nonlazy_invalid_proposals_remain_on_diagonal():
    complete = exact_transition_matrix(Graph(4, combinations(range(4), 2)))
    assert complete.matrix[0, 0] == pytest.approx(1)
    graph = Graph(5, [(0, 1), (1, 2), (0, 2), (3, 4)])
    kernel = exact_transition_matrix(graph)
    assert np.all(np.diag(kernel.matrix) > .5)


@pytest.mark.parametrize("length,branches", [(0, 2), (1, 1), (1, 2), (3, 4)])
def test_exact_parallel_levels_at_every_attainable_rank(length, branches):
    graph = Graph(5, [(0, 1), (1, 2), (0, 2), (3, 4)])
    for delta in (0, .05, 1 / (branches + 1), .5, .9, 1):
        result = exact_parallel_rejection_probability(graph, triangle_count, length, branches, delta)
        assert result["rejection_probability"] <= delta + 1e-13
        assert result["superuniform_within_numeric_tolerance"]
        assert result["sampling_performed"] is False
        assert result["power_audit"]["detailed_balance_error"] < 1e-13
        if length == 0:
            assert result["rejection_probability"] == (1 if delta == 1 else 0)


def test_tiny_brute_observation_center_and_branch_tree_matches_binomial_sum():
    graph = Graph(5, [(0, 1), (1, 2), (0, 2), (3, 4)])
    kernel = exact_transition_matrix(graph)
    transition, branches, delta = kernel.matrix, 2, 1 / 3
    values = [triangle_count(g) for g in kernel.graphs]
    brute = 0.0
    for x, y in product(range(len(values)), repeat=2):
        for endpoints in product(range(len(values)), repeat=branches):
            pvalue = (1 + sum(values[z] >= values[x] for z in endpoints)) / (branches + 1)
            if pvalue <= delta:
                brute += transition[x, y] * math.prod(transition[y, z] for z in endpoints) / len(values)
    result = exact_parallel_rejection_probability(graph, triangle_count, 1, branches, delta)
    assert result["rejection_probability"] == pytest.approx(brute, abs=1e-14)


def test_parallel_audit_replay_seeds_ties_and_all_proposal_counts():
    graph = Graph(5, [(0, 1), (1, 2), (0, 2), (3, 4)])
    first = parallel_conditional_test(graph, "triangle_count", 24, 7, np.random.default_rng(10031))
    second = parallel_conditional_test(graph, "triangle_count", 24, 7, np.random.default_rng(10031))
    assert first == second
    assert first["total_proposals"] == 8 * 24 == first["step_counts"]["proposals"]
    counts = first["step_counts"]
    assert sum(value for key, value in counts.items() if key != "proposals") == counts["proposals"]
    assert counts["lazy"] > 0 and counts["invalid_shared_endpoint"] > 0
    assert counts["successful_switch"] > 0
    assert first["p_value"] == (1 + first["tail_count"]) / 8
    assert len({tuple(seed["spawn_key"]) for seed in first["branch_seeds"]}) == 7
    assert first["center_seed"] not in first["branch_seeds"]
    # Replay without consuming the root RNG again.
    def advance(source, seed):
        rng = np.random.default_rng(np.random.SeedSequence(seed["entropy"], spawn_key=tuple(seed["spawn_key"])))
        for _ in range(24):
            source = switch_step(source, rng)
        return source
    center = advance(graph, first["center_seed"])
    endpoints = [advance(center, seed) for seed in first["branch_seeds"]]
    assert [triangle_count(g) for g in endpoints] == first["replicate_statistics"]
    assert all(degree_sequence(g) == degree_sequence(graph) for g in endpoints)
    tied = parallel_conditional_test(graph, lambda g: len(g.edges), 3, 7, np.random.default_rng(2))
    assert tied["p_value"] == 1 and tied["equal_ties"] == 7


def test_degenerate_and_zero_length_chains_count_steps_and_preserve_labels():
    empty = parallel_conditional_test(Graph(6, []), triangle_count, 3, 2, np.random.default_rng(1))
    assert empty["step_counts"]["degenerate"] == 9 and empty["p_value"] == 1
    graph = Graph(4, [(0, 1), (2, 3)])
    result, counts = switch_step(graph, np.random.default_rng(12), return_diagnostics=True)
    assert counts["proposals"] == 1 and degree_sequence(result) == (1, 1, 1, 1)
    zero = parallel_conditional_test(graph, triangle_count, 0, 2, np.random.default_rng(1))
    assert zero["p_value"] == 1 and zero["total_proposals"] == 0


def test_resource_limits_invalid_design_and_multiple_statistics_are_explicit():
    graph = Graph(4, [(0, 1), (2, 3)])
    with pytest.raises(ParallelNullLimit):
        parallel_conditional_test(graph, triangle_count, 10, 9, np.random.default_rng(1), max_total_steps=99)
    with pytest.raises(ParallelNullLimit):
        exact_transition_matrix(graph, {"max_pool_size": 1})
    with pytest.raises(ValueError, match="public"):
        exact_transition_matrix(graph, {"true_b": 0})
    with pytest.raises(TypeError, match="multiple"):
        parallel_conditional_test(graph, [triangle_count, triangle_count], 1, 2, np.random.default_rng(1))
    for value in (-1, 1.1, True):
        with pytest.raises(ValueError):
            parallel_conditional_test(graph, triangle_count, value, 2, np.random.default_rng(1))
    with pytest.raises(TypeError, match="explicit"):
        switch_step(graph, None)
    with pytest.raises(ValueError, match="finite real"):
        parallel_conditional_test(graph, lambda g: float("nan"), 1, 2, np.random.default_rng(1))


def test_precomputed_complete_pool_cache_aliases_and_incomplete_pool_rejection(monkeypatch):
    import ihr.stage4_parallel_null as module
    graph = Graph(4, [(0, 1), (2, 3)])
    complete = (graph, Graph(4, [(0, 2), (1, 3)]), Graph(4, [(0, 3), (1, 2)]))
    clear_transition_cache()
    def forbidden(*args, **kwargs):
        raise AssertionError("caller-supplied/cached pool must not be enumerated again")
    monkeypatch.setattr(module, "exact_degree_distribution", forbidden)
    first = exact_transition_matrix(graph, {"max_states": 3}, pool=complete)
    assert not first.diagnostics["cache_hit"]
    cached = exact_transition_matrix(graph)
    assert cached.diagnostics["cache_hit"] and cached.matrix is first.matrix
    level = exact_parallel_rejection_probability(graph, triangle_count, 2, 3, .25, kernel=first)
    assert level["rejection_probability"] == 0
    with pytest.raises(ValueError, match="aliases"):
        exact_transition_matrix(graph, {"max_states": 3, "max_graphs": 4})
    clear_transition_cache()
    with pytest.raises(ValueError, match="incomplete"):
        exact_transition_matrix(graph, pool=(graph,))


def test_exact_rank_budget_and_public_settings_apply_to_reused_kernel(monkeypatch):
    import ihr.stage4_parallel_null as module
    graph = Graph(4, [(0, 1), (2, 3)])
    kernel = exact_transition_matrix(graph)
    with pytest.raises(ValueError, match="public"):
        exact_parallel_rejection_probability(graph, triangle_count, 1, 3, .05,
                                             {"true_b": 0}, kernel=kernel)
    ticks = iter(range(100))
    monkeypatch.setattr(module.time, "perf_counter", lambda: next(ticks))
    with pytest.raises(ParallelNullLimit, match="time limit"):
        exact_parallel_rejection_probability(graph, triangle_count, 1, 3, .05,
                                             {"time_limit": .1}, kernel=kernel)


def test_s0_kernel_runner_integration_complete_pool_rank_keys_and_zero_length_ties():
    from ihr.stage4_validation import kernel_checks
    result = kernel_checks({"formula_absolute_tolerance": 1e-10,
        "kernel_max_n_all_pools": 3, "kernel_lengths": [0, 1],
        "kernel_replicates": [1, 3], "kernel_significance": [.05, .5],
        "kernel_n6_degree": [2] * 6, "seed": 107})
    assert result["status"] == "passed"
    complete = next(row for row in result["checks"] if row["check"] == "complete_n6_degree_two_pool")
    assert complete["graphs"] == 70 and complete["passed"]
    ranks = [row for row in result["exact_rank_designs"] if row["statistic"] in {"triangles", "C1"}]
    assert len(ranks) == 16
    for row in ranks:
        assert row["alpha"] == row["significance"]
        assert row["rejection_probability"] <= row["alpha"] + 1e-12
        assert row["status"] == "complete"
        assert row["ties"] == "greater_than_or_equal_conservative"
        if row["L"] == 0:
            assert row["rejection_probability"] == 0
    assert any(row["rejection_probability"] > 0 for row in ranks if row["L"] == 1)
