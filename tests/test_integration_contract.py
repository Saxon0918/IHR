"""Cross-module checks for information boundaries and real-data semantics."""
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from ihr import api, io, experiments
from ihr.data import Graph, Hypergraph, all_pairs, pairs_of, project
from ihr.theory import uniform_stats, heterogeneous_stats


def _decision_view(prediction):
    # Runtime diagnostics need not be deterministic; scientific outputs must be.
    return prediction.edges, prediction.scores, prediction.decisions, prediction.information_regime


def _public_config(method="public_uniform"):
    return {"method": method, "max_order": 3, "rho_fixed": .15,
            "pi_fixed": {3: .2}, "inference": {"exact_limit": 18},
            "fit": {"outer_iterations": 1, "initializations": ["no_high"]}}


def test_graph_only_signature_and_separate_oracle_entry():
    ordinary = inspect.signature(api.reconstruct)
    assert tuple(ordinary.parameters) == ("graph", "public_config", "rng")
    assert not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in ordinary.parameters.values())
    oracle = inspect.signature(api.oracle_reconstruct)
    assert "oracle_parameters" in oracle.parameters
    graph = Graph(3, all_pairs(3))
    with pytest.raises(TypeError):
        api.reconstruct(graph, truth=Hypergraph(3, [(0, 1, 2)]))
    with pytest.raises(ValueError, match="graph-only"):
        api.reconstruct(graph, {"method": "oracle_heterogeneous", "rho": .15, "pi": {3: .2}})
    prediction = api.oracle_reconstruct(
        graph, {"rho": .15, "pi": {3: .2}, "higher_edges": {(0, 1, 2)}},
        {"method": "oracle_z"}, np.random.default_rng(1))
    assert prediction.information_regime == "oracle_structure"
    assert prediction.diagnostics["true_Z_given"] is True


@pytest.mark.parametrize("method", ["pairwise", "triangles_residual", "public_uniform", "local_public", "estimated_uniform"])
def test_same_projection_and_same_rng_have_identical_public_outputs(method):
    truths = [Hypergraph(4, [(0, 1, 2)]),
              Hypergraph(4, [(0, 1, 2), (0, 1)]),
              Hypergraph(4, [(0, 1), (0, 2), (1, 2)])]
    graphs = [project(truth)[0] for truth in truths]
    assert graphs[0] == graphs[1] == graphs[2]
    predictions = [api.reconstruct(g, _public_config(method), np.random.default_rng(2026)) for g in graphs]
    assert all(_decision_view(p) == _decision_view(predictions[0]) for p in predictions)
    assert all("oracle" not in p.information_regime for p in predictions)


def test_true_labels_and_neighbor_truth_files_do_not_affect_graph_api(tmp_path, monkeypatch):
    graph = Graph(4, pairs_of((0, 1, 2)))
    graph_file, truth_file = tmp_path / "graph.json", tmp_path / "truth.json"
    io.save_graph(graph_file, graph)
    io.save_truth(truth_file, Hypergraph(4, [(0, 1, 2)]), {"true_rho": .15})
    original_graph = io.load_graph(graph_file)
    first = api.reconstruct(original_graph, _public_config(), np.random.default_rng(22))
    # Change all private material while retaining the same observed graph.
    io.save_truth(truth_file, Hypergraph(4, [(0, 1), (0, 2), (1, 2)]),
                  {"true_rho": .99, "true_pi": .001, "true_communities": [0, 1, 2, 3]})
    graph_object = json.loads(graph_file.read_text())
    graph_object.update({"truth": [[0, 1]], "true_rho": .99, "true_community": [3, 2, 1, 0]})
    graph_file.write_text(json.dumps(graph_object))
    modified_graph = io.load_graph(graph_file)
    assert modified_graph == original_graph
    def forbidden(*args, **kwargs):
        raise AssertionError("graph-only reconstruction tried to read a file or truth")
    monkeypatch.setattr(io, "load_truth", forbidden)
    monkeypatch.setattr(Path, "read_text", forbidden)
    second = api.reconstruct(modified_graph, _public_config(), np.random.default_rng(22))
    assert _decision_view(first) == _decision_view(second)


def test_equal_prior_same_graph_negative_control():
    # Restricted two-hypothesis experiment from T1, not a claim of full-model
    # optimality: a graph-only output can correctly identify at most one truth.
    alternatives = [Hypergraph(3, [(0, 1, 2)]), Hypergraph(3, [(0, 1, 2), (0, 1)])]
    graphs = [project(h)[0] for h in alternatives]
    assert graphs[0] == graphs[1]
    for seed in range(8):
        outputs = [api.reconstruct(g, _public_config(), np.random.default_rng(seed)).edges for g in graphs]
        assert outputs[0] == outputs[1]
        accuracy = sum(output == truth.edges for output, truth in zip(outputs, alternatives))/2
        assert accuracy <= .5


def _cornell_files(tmp_path, events, times=None):
    sizes, nodes = tmp_path / "nverts.txt", tmp_path / "simplices.txt"
    sizes.write_text("\n".join(str(len(e)) for e in events) + "\n")
    nodes.write_text("\n".join(str(node) for e in events for node in e) + "\n")
    times_file = None
    if times is not None:
        times_file = tmp_path / "times.txt"
        times_file.write_text("\n".join(map(str, times)) + "\n")
    return sizes, nodes, times_file


def test_cornell_retains_nested_events_without_simplicial_closure(tmp_path):
    events = [[10, 20, 30], [10, 20], [10, 20, 30],
              [10, 20, 30, 40], [50], [60, 60, 70]]
    sizes, nodes, _ = _cornell_files(tmp_path, events)
    truth, graph, report = io.read_cornell(sizes, nodes, max_order=3)
    assert truth.n == graph.n == 7
    assert truth.edges == {(0, 1, 2), (0, 1), (5, 6)}
    assert (0, 2) not in truth.edges and (1, 2) not in truth.edges
    assert graph.edges == {(0, 1), (0, 2), (1, 2), (5, 6)}
    assert report["duplicate_events_removed"] == 1
    assert report["duplicate_nodes_removed"] == 1
    assert report["filtered"]["above_max_order"] == 1
    assert report["filtered"]["too_small"] == 1
    assert report["isolated_nodes"] == 2
    assert report["raw_sha256"]["nverts"] == io.sha256_file(sizes)


def test_cornell_filters_large_events_before_projection_and_keeps_offsets(tmp_path):
    sizes, nodes, _ = _cornell_files(tmp_path, [[1, 2, 3, 4], [5, 6]])
    truth, graph, report = io.read_cornell(sizes, nodes, max_order=3)
    assert truth.n == 6 and truth.edges == {(4, 5)}
    assert graph.edges == {(4, 5)}
    assert report["filtered"]["above_max_order"] == 1
    assert report["isolated_nodes"] == 4


def test_cornell_node_subset_never_truncates_a_group(tmp_path):
    sizes, nodes, _ = _cornell_files(tmp_path, [[1, 2, 3, 4], [5, 6]])
    truth, graph, report = io.read_cornell(
        sizes, nodes, max_order=3, node_subset=[1, 2, 3, 5, 6, 999])
    assert report["node_labels"] == [1, 2, 3, 5, 6, 999]
    assert truth.n == graph.n == 6
    assert truth.edges == {(3, 4)} and (0, 1, 2) not in truth.edges
    assert report["filtered"]["outside_nodes"] == 1
    assert report["isolated_nodes"] == 4


def test_cornell_time_filter_preserves_raw_node_universe_and_disjoint_boundaries(tmp_path):
    sizes, nodes, times = _cornell_files(tmp_path, [[1, 2], [2, 3], [3, 4]], [0, 1, 2])
    first, gfirst, first_report = io.read_cornell(sizes, nodes, times, time_start=0, time_end=1)
    second, gsecond, second_report = io.read_cornell(sizes, nodes, times, time_start=1, time_end=2)
    assert first.n == second.n == gfirst.n == gsecond.n == 4
    assert first.edges == {(0, 1)} and second.edges == {(1, 2)}
    assert not first.edges.intersection(second.edges)
    assert first_report["isolated_nodes"] == second_report["isolated_nodes"] == 2


@pytest.mark.parametrize("kind", ["missing_node", "extra_node", "negative_count", "missing_time", "nonfinite_time"])
def test_cornell_rejects_inconsistent_record_counts(tmp_path, kind):
    sizes, nodes, times = _cornell_files(tmp_path, [[1, 2, 3], [4, 5]], [10, 20])
    if kind == "missing_node":
        nodes.write_text("1 2 3 4")
    elif kind == "extra_node":
        nodes.write_text("1 2 3 4 5 6")
    elif kind == "negative_count":
        sizes.write_text("-1 6")
    elif kind == "missing_time":
        times.write_text("10")
    else:
        times.write_text("10 nan")
    with pytest.raises(ValueError):
        io.read_cornell(sizes, nodes, times)


def test_cornell_time_window_needs_times_file(tmp_path):
    sizes, nodes, _ = _cornell_files(tmp_path, [[1, 2]])
    with pytest.raises(ValueError):
        io.read_cornell(sizes, nodes, time_start=0)


def test_graph_truth_roundtrip_keeps_isolated_nodes_and_distinct_schemas(tmp_path):
    truth = Hypergraph(9, [(0, 1, 2), (0, 1)])
    graph = project(truth)[0]
    io.save_graph(tmp_path / "graph.json", graph)
    io.save_truth(tmp_path / "truth.json", truth)
    assert io.load_graph(tmp_path / "graph.json") == graph
    assert io.load_truth(tmp_path / "truth.json") == truth
    observed = json.loads((tmp_path / "graph.json").read_text())
    assert "hyperedges" not in observed and "metadata" not in observed
    assert observed["n"] == 9


@pytest.mark.parametrize("max_order", [1, 3.7, True, "3"])
def test_public_api_oracle_and_cornell_reject_invalid_max_order(tmp_path, max_order):
    graph = Graph(3, all_pairs(3))
    with pytest.raises(ValueError, match="max_order"):
        api.reconstruct(graph, {"method": "pairwise", "max_order": max_order})
    with pytest.raises(ValueError, match="max_order"):
        api.oracle_reconstruct(graph, {"rho": .15, "pi": {3: .2}}, {"max_order": max_order})
    sizes, nodes, _ = _cornell_files(tmp_path, [[1, 2, 3]])
    with pytest.raises(ValueError, match="max_order"):
        io.read_cornell(sizes, nodes, max_order=max_order)


def test_s0_instance_theory_comes_from_generator_probabilities():
    spec = {"n": 12, "delta2": -.3, "delta3": .2, "c2": .8, "c3": 1.2}
    config = {"experiment": "e1", "max_order": 3,
              "algorithm": {"prior_degree": 99, "pi_fixed": {3: .9}}}
    truth, graph, oracle, metadata, theoretical = experiments.make_instance(spec, config, 22)
    p2 = .8*12**(-1.3)
    p3 = 1.2*12**(-1.8)
    assert oracle["rho"] == p2 and oracle["pi"] == {3: p3}
    assert theoretical == uniform_stats(12, p2, p3)
    assert metadata["generator"] == "S0_independent_Bernoulli"
    assert graph == project(truth)[0]
    # Changing public fitting priors has no effect on the data-generating law.
    alternative = {**config, "algorithm": {"prior_degree": .01, "pi_fixed": {3: .001}}}
    other_truth, other_graph, _, _, other_theory = experiments.make_instance(spec, alternative, 22)
    assert other_truth == truth and other_graph == graph and other_theory == theoretical


def test_e3_pure_and_positive_controls_share_background_not_generator_prior():
    config = {"experiment": "e3", "max_order": 3, "n": [12],
              "sigma_u": [1.5], "background_degree": [2.], "higher_degree": [.5],
              "pure_dyad": [False, True], "background_kind": "degree_block", "blocks": 3, "gamma": 2.}
    positive_spec, negative_spec = list(experiments.specifications(config))
    assert {k: v for k, v in positive_spec.items() if k != "pure_dyad"} == {
        k: v for k, v in negative_spec.items() if k != "pure_dyad"}
    positive, gp, op, mp, tp = experiments.make_instance(positive_spec, config, 2026)
    negative, gn, on, mn, tn = experiments.make_instance(negative_spec, config, 2026)
    assert {e for e in positive.edges if len(e) == 2} == negative.edges
    assert all(len(e) == 2 for e in negative.edges)
    assert gn.edges == negative.edges and gp == project(positive)[0]
    assert op["rho"] == on["rho"] and mp["latent"] == mn["latent"]
    # Oracle is not told the negative control contains no high-order edges.
    assert op["pi"] == on["pi"] and op["pi"][3] > 0
    assert mp["generator_pi"] == op["pi"] and mn["generator_pi"] == {3: 0.}
    assert mn["prior_given_to_oracle"] == "positive_control_prior_even_for_pure_dyad"
    expected = heterogeneous_stats(12, on["rho"], {3: 0.})
    for key in ("hidden2", "false3", "expected_m2", "expected_m3", "oracle_risk2", "oracle_risk3_coord"):
        assert tn[key] == pytest.approx(expected[key])
    assert tn["hidden2"] == tn["expected_m3"] == 0
    assert tp["expected_m3"] > 0
    assert np.mean(list(op["rho"].values())) == pytest.approx(2/12, abs=1e-12)
