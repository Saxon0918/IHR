"""Graph-only permissions, immutable evidence and source-gated experiment contracts."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from ihr.data import Graph, Hypergraph
from ihr.io import write_json
from ihr.pooled_moments import fit_pooled_moments
from ihr.stage3_types import SharedEstimate
from ihr import stage3_experiments as stage


@pytest.mark.parametrize("field", ["truth", "true_b", "true_tau", "true_u", "true_rho", "oracle_parameters"])
def test_shared_estimator_rejects_evaluation_only_settings(field):
    with pytest.raises(ValueError, match="forbidden"):
        fit_pooled_moments(Graph(4, ((0, 1),)), {field: 1}, np.random.default_rng(0))


def test_changing_evaluation_labels_does_not_change_shared_fit():
    graph = Graph(5, ((0, 1), (1, 2), (2, 3)))
    labels = [Hypergraph(5, graph.edges), Hypergraph(5, ((0, 1, 2),))]
    answers = [fit_pooled_moments(graph, {"mode": "MOM-ASYM-PROJECTED"}, np.random.default_rng(23))
               for _ in labels]
    assert (answers[0].kappa3, answers[0].alpha, answers[0].tau) == (answers[1].kappa3, answers[1].alpha, answers[1].tau)


def test_stage3_streams_have_no_collision_in_declared_plan():
    values = [stage.stage3_seed(20261202031, ns, si, rep, stream)
              for ns in (30, 31, 32, 320, 321, 322) for si in range(10)
              for rep in range(20) for stream in (0, 100, 101)]
    assert len(values) == len(set(values))


def _fixture(root):
    path = root / "configs/stage3/fixture.yaml"
    path.parent.mkdir(parents=True)
    config = {"experiment": "d1_smoke", "seed": 919, "seed_namespace": 31, "split": "smoke",
              "repetitions": 1, "methods": ["MOM-RE3"], "scenarios": [
                  {"id": "one", "generator": "GEN-IID", "n": 6, "a_n": 2, "tau": .5, "b": .2}]}
    path.write_text(yaml.safe_dump(config))
    version = stage.stage3_version(root)
    write_json(root / "reports/stage3/source_tests.json", {"status": "passed", **version})
    write_json(root / "reports/stage3/g0_gate.json", {"status": "passed", **version})
    return path


def test_completed_and_partial_resume_refuse_mutated_graph(tmp_path, monkeypatch):
    path = _fixture(tmp_path)
    monkeypatch.setattr(stage, "_fit", lambda graph, method, config, rng: (
        SharedEstimate(graph.n, -2., .5, .2, 2., method, diagnostics={"status": "ok", "converged": True}), None))
    output = stage.run_stage3(path, tmp_path)
    (tmp_path / "reports/stage3/results_manifest.json").unlink()
    assert stage.run_stage3(path, tmp_path) == output
    assert (tmp_path / "reports/stage3/results_manifest.json").exists()
    graph_path = next(output.glob("instances/*/graph.json"))
    original = graph_path.read_text(); graph_path.write_text(original.replace('"n": 6', '"n": 5'))
    with pytest.raises(ValueError, match="artifact changed"):
        stage.run_stage3(path, tmp_path)
    (output / "run_manifest.json").unlink()
    with pytest.raises(ValueError, match="Immutable input changed"):
        stage.run_stage3(path, tmp_path)


def test_changed_source_cannot_reuse_old_test_gate(tmp_path):
    path = _fixture(tmp_path)
    protocol = tmp_path / "docs/stage3_protocol.md"; protocol.parent.mkdir()
    protocol.write_text("source change")
    with pytest.raises(RuntimeError, match="Current-source"):
        stage.run_stage3(path, tmp_path)


def test_later_stages_are_not_implicitly_enabled(tmp_path):
    path = tmp_path / "later.yaml"
    path.write_text(yaml.safe_dump({"experiment": "d2_confirmation", "split": "confirmation"}))
    with pytest.raises(ValueError, match="separately frozen"):
        stage.run_stage3(path, tmp_path)


def test_quadrature_refinement_keeps_original_estimate(monkeypatch):
    calls = []
    def fake(graph, settings, rng):
        calls.append(settings)
        initial = len(calls) == 1
        return SharedEstimate(graph.n, -2., .5, .3 if initial else .31, 2., settings["mode"],
                              diagnostics={"quadrature_warning": initial, "wall_seconds": 0.})
    monkeypatch.setattr(stage, "fit_pooled_moments", fake)
    fitted, _ = stage._fit(Graph(5, ((0, 1),)), "MOM-RE3", {"moments": {"time_limit": 90}}, np.random.default_rng(0))
    assert calls[1]["quadrature_order"] == 128 and calls[1]["quadrature_audit_order"] == 256
    assert 0 < calls[1]["time_limit"] <= 90
    assert fitted.diagnostics["quadrature_escalation"]["initial_estimate"]["kappa3"] == .3
    assert fitted.kappa3 == .31


def test_native_sampler_quality_is_not_lost_in_fit_convergence():
    diag = {"converged": True, "final_inference": {"sampling_quality": "engineering_warning"}}
    assert stage._quality(diag) == "sampling_warning"
    diag["converged"] = False
    assert stage._quality(diag) == "fit_and_sampling_warning"
