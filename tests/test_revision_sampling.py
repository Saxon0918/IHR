"""Joint diagnostic states: exact laws, native transitions, and boundaries."""
from itertools import combinations
import inspect
import math

import numpy as np
import pytest
from scipy.special import expit

from ihr.data import Graph, all_pairs, pairs_of
from ihr.parameter_sensitivity import exact_posterior_reference
from ihr.revision_sampling import sample_fixed_joint


def test_default_diagnostic_budget_and_reproducibility():
    graph = Graph(3, all_pairs(3))
    first = sample_fixed_joint(graph, .5, .1, {}, np.random.default_rng(19))
    second = sample_fixed_joint(graph, .5, .1, {}, np.random.default_rng(19))
    assert np.array_equal(first.joint_samples, second.joint_samples)
    assert first.joint_samples.shape == (124, 1)
    assert first.diagnostics["chain_draws"] == [31] * 4
    assert first.diagnostics["retained_post_burn_sweeps"] == list(range(32, 1001, 32))
    assert first.diagnostics["diagnostic_stride"] == 32
    assert first.diagnostics["primary_marginal_estimator"] is False


def test_exact_independent_components_generate_the_full_joint_law():
    edges = ((0, 1, 2), (0, 3, 4))
    graph = Graph(5, {pair for edge in edges for pair in pairs_of(edge)})
    rows = []
    config = {"burn_in": 0, "samples": 32, "diagnostic_stride": 1}
    for seed in range(32):
        result = sample_fixed_joint(graph, .5, .1, config, np.random.default_rng(seed))
        assert len(result.diagnostics["components"]) == 2
        assert result.diagnostics["all_components_exact"]
        rows.extend(result.joint_samples)
    rows = np.asarray(rows)
    p = .1 / (.1 + .9 * .5 ** 3)
    for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)):
        expected = (p if a else 1 - p) * (p if b else 1 - p)
        actual = np.mean((rows[:, 0] == a) & (rows[:, 1] == b))
        assert actual == pytest.approx(expected, abs=.035)


def test_gibbs_joint_frequencies_match_small_graph_exact_reference():
    graph = Graph(4, all_pairs(4))
    reference = exact_posterior_reference(graph, .5, .2)
    config = {"exact_limit": 0, "gibbs_backend": "python", "burn_in": 100,
              "samples": 256, "diagnostic_stride": 8}
    rows = np.concatenate([sample_fixed_joint(graph, .5, .2, config, np.random.default_rng(seed)).joint_samples
                           for seed in range(8)])
    frequencies = np.array([np.mean(np.all(rows == state, axis=1)) for state in reference.joint_states])
    assert np.abs(frequencies - reference.probabilities).sum() / 2 < .12
    assert rows.mean(axis=0) == pytest.approx(list(reference.marginal_prob.values()), abs=.07)


def test_native_kernel_is_identical_to_direct_conditionals_and_endpoint_rule():
    graph = Graph(4, all_pairs(4))
    rho, pi = .45, .15
    config = {"exact_limit": 0, "gibbs_backend": "python", "burn_in": 7,
              "samples": 25, "chains": 4, "diagnostic_stride": 4, "gibbs_chunk_sweeps": 3}
    result = sample_fixed_joint(graph, rho, pi, config, np.random.default_rng(873))
    component = result.diagnostics["components"][0]
    expected = []
    targets = set(result.diagnostics["retained_post_burn_sweeps"])
    candidates = result.candidates
    for chain, seed in enumerate(component["chain_seeds"]):
        rng = np.random.default_rng(seed)
        state = (np.zeros(4, dtype=np.int8) if chain == 0 else np.ones(4, dtype=np.int8) if chain == 1
                 else (rng.random(4) < (pi if chain % 2 == 0 else .5)).astype(np.int8))
        for sweep in range(7 + 25):
            order, uniforms = rng.permutation(4), rng.random(4)
            for position, i in enumerate(order):
                covered = {a for j, edge in enumerate(candidates) if j != i and state[j] for a in pairs_of(edge)}
                new_count = sum(a not in covered for a in pairs_of(candidates[i]))
                logodds = math.log(pi / (1 - pi)) - new_count * math.log(rho)
                state[i] = uniforms[position] < expit(logodds)
            if sweep + 1 - 7 in targets:
                expected.append(state.copy())
    assert np.array_equal(result.joint_samples, expected)
    assert component["completed_sweeps"] == 4 * 32


def test_null_and_no_candidate_states_are_analytic():
    graph = Graph(4, all_pairs(4))
    null = sample_fixed_joint(graph, .3, 0, {}, np.random.default_rng(11))
    assert not null.joint_samples.any()
    assert null.diagnostics["components"][0]["kind"] == "analytic_null"
    empty = sample_fixed_joint(Graph(4, {(0, 1)}), .3, .1, {}, np.random.default_rng(11))
    assert empty.joint_samples.shape == (124, 0)
    assert empty.candidates == ()
    with pytest.raises(ValueError, match="zero probability"):
        sample_fixed_joint(graph, 0, 0, {}, np.random.default_rng(11))


def test_boundary_components_are_exact_or_explicitly_rejected():
    graph = Graph(4, all_pairs(4))
    triples = tuple(combinations(range(4), 3))
    priors = dict(zip(triples, [0, 1, .2, .3]))
    rho = dict.fromkeys(all_pairs(4), .3)
    rho[(0, 1)] = 0
    exact = sample_fixed_joint(graph, rho, priors, {}, np.random.default_rng(71))
    assert not exact.joint_samples[:, 0].any()
    assert exact.joint_samples[:, 1].all()
    with pytest.raises(ValueError, match="requires exact sampling"):
        sample_fixed_joint(graph, rho, priors, {"exact_limit": 0}, np.random.default_rng(71))
    certain = sample_fixed_joint(graph, .3, 1, {}, np.random.default_rng(71))
    assert certain.joint_samples.all()
    with pytest.raises(ValueError, match="zero probability"):
        sample_fixed_joint(Graph(4, ()), .3, 1, {}, np.random.default_rng(71))


def test_joint_sample_cap_keeps_declared_gibbs_budget():
    result = sample_fixed_joint(Graph(3, all_pairs(3)), .5, .2,
                                {"max_joint_samples": 16, "diagnostic_stride": 1,
                                 "exact_limit": 0, "gibbs_backend": "python"},
                                np.random.default_rng(1))
    assert result.joint_samples.shape == (16, 1)
    assert result.diagnostics["chain_draws"] == [4] * 4
    assert result.diagnostics["retained_post_burn_sweeps"] == [1, 334, 667, 1000]
    assert result.diagnostics["components"][0]["completed_sweeps"] == 4 * 1500


def test_truth_is_not_an_input_and_primary_posterior_is_untouched(monkeypatch):
    assert "truth" not in inspect.signature(sample_fixed_joint).parameters
    import ihr.inference as native

    def forbidden(*args, **kwargs):
        pytest.fail("Diagnostic adapter must not invoke or replace the primary posterior")

    monkeypatch.setattr(native, "posterior", forbidden)
    result = sample_fixed_joint(Graph(3, all_pairs(3)), .5, .1, {}, np.random.default_rng(12))
    assert result.diagnostics["truth_used"] is False
    with pytest.raises(ValueError, match="graph-only"):
        sample_fixed_joint(Graph(3, all_pairs(3)), .5, .1, {"truth": object()}, np.random.default_rng(12))


@pytest.mark.parametrize("config,error", [
    ({"max_joint_samples": 129}, ValueError),
    ({"max_joint_samples": 2}, ValueError),
    ({"diagnostic_stride": 1001}, ValueError),
    ({"memory_cap_mb": .0001}, MemoryError),
    ({"max_candidates": 0}, ValueError),
    ({"noise": {"sensitivity": .9}}, ValueError),
])
def test_budget_and_support_configuration_is_explicit(config, error):
    with pytest.raises(error):
        sample_fixed_joint(Graph(3, all_pairs(3)), .5, .1, config, np.random.default_rng(12))
