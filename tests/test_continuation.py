"""Continuation authorization and orchestration regression fixtures, not results."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from ihr import api, background, experiments
from ihr.data import Graph, Hypergraph, all_pairs
from ihr.inference import posterior
from ihr.io import write_json
from ihr.provenance import source_version


def project(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src/probe.py").write_text("FIXTURE=True\n")
    (tmp_path / "configs").mkdir()
    return tmp_path


def authorize(root):
    write_json(root / "reports/continuation_authorization.json", {"authorized": True,
        "authorized_by": "human_user", "user_instruction": "Continue outstanding experiments",
        "original_gate_status": "inconclusive_or_no_go"})


def test_explicit_continuation_preserves_failed_gate_and_still_requires_e0(tmp_path):
    root = project(tmp_path)
    authorize(root)
    old = {"status": "inconclusive_or_no_go", "source_sha256": "original"}
    write_json(root / "reports/oracle_gate.json", old)
    config = {"methods": ["estimated_degree"], "exploratory_continuation": True}
    with pytest.raises(RuntimeError, match="E0"):
        experiments._check_gates(config, root)
    write_json(root / "reports/e0/run_manifest.json", {"status": "passed", "source_sha256": source_version(root)["source_sha256"]})
    experiments._check_gates(config, root)
    assert json.loads((root / "reports/oracle_gate.json").read_text()) == old
    with pytest.raises(RuntimeError, match="Unknown-background"):
        experiments._check_gates({"methods": ["estimated_degree"]}, root)
    info = experiments._continuation_metadata(config, root)
    assert info["original_oracle_gate_overridden"] is False
    assert info["research_stage"] == "user_authorized_exploratory_continuation"


def test_config_flag_cannot_substitute_for_authorization(tmp_path):
    root = project(tmp_path)
    with pytest.raises(RuntimeError, match="authorization"):
        experiments._continuation_metadata({"exploratory_continuation": True}, root)
    write_json(root / "reports/continuation_authorization.json", {"authorized": True, "authorized_by": "model"})
    with pytest.raises(RuntimeError, match="Invalid human"):
        experiments._continuation_metadata({"exploratory_continuation": True}, root)
    with pytest.raises(ValueError, match="project-relative"):
        experiments._continuation_metadata({"exploratory_continuation": True, "continuation_authorization": "../escape.json"}, root)


def test_sparse_zero_storage_keeps_algorithm_candidate_membership():
    graph = Graph(4, [(0, 1), (0, 2), (1, 2)])
    result = api.reconstruct(graph, {"method": "public_uniform", "rho_fixed": .1, "pi_fixed": {3: 0.}}, np.random.default_rng(1))
    assert (0, 1, 2) in result.candidate_edges
    assert (0, 1, 2) not in result.scores
    assert result.score_orders == (2, 3)


def test_uniform_efficiency_generator_never_enumerates_heterogeneous_triples(monkeypatch):
    monkeypatch.setattr(experiments, "heterogeneous_stats", lambda *a: pytest.fail("E6 must not enumerate triples"))
    monkeypatch.setattr(experiments, "heterogeneous_parameters", lambda *a: pytest.fail("E6 must not allocate dense rho dict"))
    spec = {"n": 3000, "background_degree": 2., "higher_degree": 1., "pure_dyad": False}
    truth, graph, oracle, metadata, theory = experiments.make_instance(spec, {"experiment": "e6", "generator": "uniform_sparse"}, 1)
    assert truth.n == graph.n == 3000
    assert isinstance(oracle["rho"], float)
    assert metadata["generator"] == "S0_uniform_sparse_efficiency"
    assert theory["expected_m2"] > 0


def test_method_overrides_and_shared_fit_preserve_two_method_seeds(tmp_path, monkeypatch):
    root = project(tmp_path)
    monkeypatch.setattr(experiments, "_check_gates", lambda *a: None)
    calls = []
    def fake_fit(graph, model, max_order, config, rng):
        calls.append((model, config))
        rho = {a: float(rng.uniform(.1, .2)) for a in all_pairs(graph.n)}
        pi = {3: .05}
        post = posterior(graph, rho, pi, max_order, {"exact_limit": 14}, np.random.default_rng(1))
        return SimpleNamespace(rho=rho, pi=pi, posterior=post, diagnostics={"status": "engineering_converged", "converged": True})
    monkeypatch.setattr(background, "fit_background", fake_fit)
    config = {"experiment": "e3", "n": [6], "sigma_u": [0.], "background_degree": [1.],
              "higher_degree": [.5], "pure_dyad": [False], "repetitions": 1, "method_repetitions": 2,
              "seed": 1, "bootstrap": 20, "methods": ["estimated_degree_block", "local_estimated_degree_block"],
              "shared_fit_groups": [["estimated_degree_block", "local_estimated_degree_block"]],
              "algorithm": {"fit": {"outer_iterations": 2}, "inference": {"exact_limit": 14}}}
    path = root / "configs/fixture.yaml"; path.write_text(yaml.safe_dump(config))
    run = experiments.run_experiment(path, root)
    rows = json.loads((run / "records.json").read_text())
    assert len(calls) == 2
    assert all(row["status"] == "ok" for row in rows)
    global_rows = {r["method_seed"]: r for r in rows if r["method"] == "estimated_degree_block" and r["decision"] == "marginal_0.5"}
    local_rows = {r["method_seed"]: r for r in rows if r["method"] == "local_estimated_degree_block"}
    assert set(global_rows) == set(local_rows)
    for seed in global_rows:
        assert global_rows[seed]["fitted_parameter_sha256"] == local_rows[seed]["fitted_parameter_sha256"]
    experiments.run_experiment(path, root, resume=True)
    assert len(calls) == 2


def test_resource_preflight_skips_large_pair_model_without_running_it(tmp_path, monkeypatch):
    root = project(tmp_path)
    monkeypatch.setattr(experiments, "_check_gates", lambda *a: None)
    monkeypatch.setattr(experiments, "make_instance", lambda *a: (Hypergraph(3000, [(0, 1)]), Graph(3000, [(0, 1)]), None, {}, {}))
    original = experiments.reconstruct
    def observed(graph, config, rng):
        assert "estimated" not in config["method"]
        return original(graph, config, rng)
    monkeypatch.setattr(experiments, "reconstruct", observed)
    config = {"experiment": "e6", "n": [3000], "methods": ["pairwise", "estimated_degree"],
              "repetitions": 1, "bootstrap": 10, "resource_limits": {"max_method_rss_bytes": 2**30}}
    path = root / "configs/resource.yaml"; path.write_text(yaml.safe_dump(config))
    run = experiments.run_experiment(path, root)
    rows = json.loads((run / "records.json").read_text())
    assert rows[0]["status"] == "ok"
    assert len([r for r in rows if r["status"] == "skipped"]) == 3


def test_noise_channels_share_latent_truth_and_cluster_id(tmp_path, monkeypatch):
    root = project(tmp_path)
    monkeypatch.setattr(experiments, "_check_gates", lambda *a: None)
    config = {"experiment": "e4", "n": [12], "sigma_u": [1.], "background_degree": [2.],
              "higher_degree": [1.], "pure_dyad": [False], "methods": ["pairwise"], "seed": 12,
              "repetitions": 1, "bootstrap": 10, "noise_parameters_known": True,
              "noise_conditions": [{"sensitivity": 1., "noise_ratio": 0.}, {"sensitivity": .8, "noise_ratio": 0.}]}
    path = root / "configs/noise.yaml"; path.write_text(yaml.safe_dump(config))
    run = experiments.run_experiment(path, root)
    rows = json.loads((run / "records.json").read_text())
    assert all(r["status"] == "ok" for r in rows)
    assert len({r["graph_seed"] for r in rows}) == 1
    assert len({r["base_instance_id"] for r in rows}) == 1
    actual = [json.loads(p.read_text())["hyperedges"] for p in run.glob("instances/*/truth.json")]
    assert actual[0] == actual[1]


def test_hard_noise_alias_is_labelled_misspecified_without_soft_candidates():
    graph = Graph(4, [(0, 1), (1, 2)])
    pred = api.oracle_reconstruct(graph, {"rho": .1, "pi": {3: .1}},
        {"method": "oracle_heterogeneous_hard", "inference": {"noise": {"s": .8, "f": .1}}})
    assert pred.diagnostics["noise"]["sensitivity"] == 1.
    assert pred.diagnostics["candidate_count"] == 0
