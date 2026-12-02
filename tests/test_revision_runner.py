"""Revision integration contracts: permissions, reproducibility, artifacts and metrics."""
from copy import deepcopy
import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml
from threadpoolctl import threadpool_limits

from ihr.data import Graph, Hypergraph, all_pairs
from ihr.inference import PosteriorResult
from ihr.io import write_json
from ihr.revision_types import ParameterEstimate
from ihr import revision_experiments as re


def test_generator_exact_expected_degree_and_stream_reproduction():
    spec = {"n": 20, "kappa2": 4, "kappa3": 1, "sigma_u": 1.5}
    first = re.generate_revision_instance(spec, 917)
    second = re.generate_revision_instance(spec, 917)
    assert first[:4] == second[:4]
    assert 2 * sum(first[2].values()) / 20 == pytest.approx(4, abs=1e-10)
    assert first[3] * math.comb(19, 2) == 1
    null = re.generate_revision_instance({**spec, "kappa3": 0}, 917)
    assert {e for e in first[1].edges if len(e) == 2} == set(null[1].edges)
    assert abs(sum(first[4]["u"])) < 1e-12


def test_experiment_and_stage_seed_namespaces_are_independent():
    args = (2026120209, "development", 1, 0, 0)
    assert re.derive_seed(*args, namespace=12) != re.derive_seed(*args, namespace=22)
    assert re.derive_seed(*args, namespace=12) == re.derive_seed(*args, namespace=12)
    assert re.derive_seed(2026120209, "smoke", 1, 0, 0, 12) != re.derive_seed(*args, namespace=12)


def test_truth_only_information_cannot_enter_normal_dispatch():
    graph = Graph(4, ((0, 1), (0, 2), (1, 2)))
    with pytest.raises(ValueError, match="Evaluation-only"):
        re.estimate_parameters(graph, "PE05", {"true_pi": .1}, np.random.default_rng(0))
    with pytest.raises(ValueError, match="not permitted"):
        re.estimate_parameters(graph, "PE05", {}, np.random.default_rng(0), known_pi=.1)
    with pytest.raises(ValueError, match="reserved"):
        re.estimate_parameters(graph, "PE05", {}, np.random.default_rng(0), oracle_dyads=graph)
    result = re.estimate_parameters(graph, "PE05", {"moments": {"kappa3_max": .01}}, np.random.default_rng(0))
    assert result.kappa3 <= .01 + 1e-12


def _small_legacy_dispatch_config():
    return {"legacy_fit": {"outer_iterations": 1, "initializations": ["no_high"],
                           "time_limit": 10, "inference": {"exact_limit": 16}}}


@pytest.mark.parametrize("method_id", ["PE01-U", "PE01-D", "PE03-U", "PE03-D"])
def test_legacy_dispatch_nondefault_public_prior_reaches_actual_fit(method_id):
    graph = Graph(6, ((0, 1), (0, 2), (1, 2), (4, 5)))
    config = {**_small_legacy_dispatch_config(), "public_kappa3": 2.5}
    original = deepcopy(config)
    with threadpool_limits(limits=1):
        result = re.estimate_parameters(graph, method_id, config, np.random.default_rng(105))
        consistent = deepcopy(config)
        consistent["legacy_fit"]["prior_expected_degree"] = {3: 2.5}
        explicit = re.estimate_parameters(graph, method_id, consistent, np.random.default_rng(105))
    assert config == original
    for fitted in (result, explicit):
        assert fitted.diagnostics["pi_initial"][3] == pytest.approx(.25)
        assert fitted.diagnostics["pi_prior_shapes"][3] == pytest.approx((2.5, 7.5))
        assert fitted.diagnostics["model"] == ("degree" if method_id.endswith("-D") else "uniform")
        assert fitted.diagnostics["learn_pi"] == method_id.startswith("PE03")
        assert fitted.diagnostics["runs"][0]["trace"][0]["pi"][3] == pytest.approx(.25)
        if method_id.startswith("PE01"):
            assert fitted.pi == pytest.approx(.25)
            assert fitted.information_regime == "graph_and_public_prior"
        else:
            assert fitted.pi != pytest.approx(.25)
            assert fitted.information_regime == "graph_only"
    assert explicit.pi == pytest.approx(result.pi)
    assert explicit.rho == pytest.approx(result.rho)


@pytest.mark.parametrize("method_id,native_degree", [
    ("PE01-U", 3.5), ("PE01-D", {3: 3.5}),
    ("PE03-U", {"3": 3.5}), ("PE03-D", {}),
])
def test_legacy_dispatch_rejects_conflicting_explicit_prior_before_fit(monkeypatch, method_id, native_degree):
    import ihr.background as background
    def must_not_fit(*args, **kwargs):
        pytest.fail("Conflicting prior declarations reached the historical fitter")
    monkeypatch.setattr(background, "fit_background", must_not_fit)
    config = {"public_kappa3": 2.5, "legacy_fit": {"prior_expected_degree": native_degree}}
    original = deepcopy(config)
    with pytest.raises(ValueError, match="Conflicting public_kappa3.*prior_expected_degree"):
        re.estimate_parameters(Graph(6, ((0, 1),)), method_id, config, np.random.default_rng(105))
    assert config == original


def test_legacy_dispatch_native_only_and_default_prior_remain_effective():
    graph = Graph(6, ((0, 1), (0, 2), (1, 2), (4, 5)))
    native = _small_legacy_dispatch_config()
    native["legacy_fit"]["prior_expected_degree"] = {"3": 3.5}
    original = deepcopy(native)
    with threadpool_limits(limits=1):
        explicit = re.estimate_parameters(graph, "PE01-U", native, np.random.default_rng(105))
        default = re.estimate_parameters(graph, "PE01-U", _small_legacy_dispatch_config(), np.random.default_rng(105))
    assert native == original
    assert explicit.pi == pytest.approx(.35)
    assert explicit.diagnostics["pi_prior_shapes"][3] == pytest.approx((3.5, 6.5))
    assert default.pi == pytest.approx(.1)
    assert default.diagnostics["pi_initial"][3] == pytest.approx(.1)


def test_legacy_dispatch_known_pi_remains_separate_from_public_prior():
    graph = Graph(6, ((0, 1), (0, 2), (1, 2), (4, 5)))
    config = {**_small_legacy_dispatch_config(), "public_kappa3": 2.5}
    with threadpool_limits(limits=1):
        result = re.estimate_parameters(graph, "PE02-U", config, np.random.default_rng(105), known_pi=.07)
    assert result.pi == pytest.approx(.07)
    assert result.diagnostics["pi_initial"][3] == pytest.approx(.07)
    assert result.diagnostics["pi_prior_shapes"][3] == pytest.approx((2.5, 7.5))
    assert result.information_regime == "oracle_pi"
    assert result.diagnostics["learn_pi"] is False


def test_null_branch_is_exact_and_does_not_hide_candidate_truncation():
    graph = Graph(3, ((0, 1), (0, 2), (1, 2)))
    post = re.fixed_revision_posterior(graph, .2, 0., {}, np.random.default_rng(0))
    assert post.higher_prob == {(0, 1, 2): 0.}
    assert post.marginal_edges == set(graph.edges)
    assert post.log_evidence == pytest.approx(3 * math.log(.2))
    with pytest.raises(ValueError, match="complete"):
        re.fixed_revision_posterior(graph, .2, 0., {"max_candidates": 0}, np.random.default_rng(0))
    with pytest.raises(ValueError, match="impossible"):
        re.fixed_revision_posterior(graph, 0., 0., {}, np.random.default_rng(0))


def test_revision_metrics_separate_infinite_nll_and_empty_f1():
    graph = Graph(3, ((0, 1), (0, 2), (1, 2)))
    edge = (0, 1, 2)
    post = PosteriorResult(higher_prob={edge: 0.}, candidate_universe=(edge,))
    positive = re.revision_structure_metrics(graph, Hypergraph(3, (edge,)), post)
    assert positive["nll_3_feasible"] is None and positive["nll_3_is_infinite"]
    assert math.isfinite(positive["clipped_nll_3_feasible"])
    null = re.revision_structure_metrics(graph, Hypergraph(3, graph.edges), post)
    assert null["ap_3"] is None and null["f1_3"] == 1 and null["fp_3"] == 0
    assert null["nll_3_feasible"] == 0
    post.higher_prob[edge] = .5
    assert re.revision_structure_metrics(graph, Hypergraph(3, graph.edges), post)["prediction_count_3"] == 0


def test_logmae_boundary_is_not_dropped_as_finite_zero():
    graph = Graph(4, ((0, 1), (0, 2), (1, 2)))
    metrics = re.parameter_metrics(graph, Hypergraph(4, ((0, 1, 2),)), .1, .05,
                                   ParameterEstimate(4, "PE05", 0., .1))
    assert metrics["logmae_infinite_all"]
    assert metrics["logmae_rho_all"] is None
    assert metrics["zero_estimated_rho_all"] == 6


def _minimal_config(root):
    cfg = {"experiment": "r2", "seed": 19, "split": "smoke", "seed_namespace": 4,
           "repetitions": 1, "scenarios": [{"id": "one", "n": 6, "kappa2": 2, "kappa3": .5,
                                           "methods": ["PE05"]}], "estimation": {}}
    path = root / "configs/revision/small.yaml"; path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump(cfg))
    write_json(root / "reports/revision/r0_gate.json", {"status": "passed", "source_sha256": re.revision_version(root)["source_sha256"]})
    return path


def test_failed_methods_resume_without_nonexistent_estimate(tmp_path, monkeypatch):
    path = _minimal_config(tmp_path)
    def failed(*args, **kwargs): raise ArithmeticError("deliberate estimator failure")
    monkeypatch.setattr(re, "estimate_parameters", failed)
    run = re.run_revision(path, tmp_path)
    manifest = json.loads((run / "run_manifest.json").read_text())
    assert manifest["status"] == "completed_with_warnings" and manifest["records"] == 1
    # Exercise partial resume, without a completed-run index shortcut.
    (run / "run_manifest.json").unlink()
    again = re.run_revision(path, tmp_path)
    rows = json.loads((again / "records.json").read_text())
    assert len(rows) == 1 and rows[0]["status"] == "numeric_error"


def test_finished_artifact_and_partial_estimate_tamper_are_refused(tmp_path, monkeypatch):
    path = _minimal_config(tmp_path)
    def good(graph, method_id, public_config, rng, **kwargs):
        return ParameterEstimate(graph.n, method_id, .2, .01,
                                 diagnostics={"converged": True, "status": "ok"})
    monkeypatch.setattr(re, "estimate_parameters", good)
    run = re.run_revision(path, tmp_path)
    result = next(run.glob("instances/*/PE05/estimate.json"))
    result.write_text(result.read_text() + " ")
    with pytest.raises(ValueError, match="artifact changed"):
        re.run_revision(path, tmp_path)
    (run / "run_manifest.json").unlink()
    with pytest.raises(ValueError, match="artifact changed"):
        re.run_revision(path, tmp_path)


def test_mutated_input_rejected_before_regeneration(tmp_path, monkeypatch):
    path = _minimal_config(tmp_path)
    monkeypatch.setattr(re, "estimate_parameters", lambda graph, *a, **k: ParameterEstimate(graph.n, "PE05", .2, .01))
    run = re.run_revision(path, tmp_path)
    (run / "run_manifest.json").unlink()
    graph_path = next(run.glob("instances/*/graph.json"))
    original = graph_path.read_text(); graph_path.write_text(original + " ")
    with pytest.raises(ValueError, match="Saved input changed"):
        re.run_revision(path, tmp_path)
    assert graph_path.read_text() == original + " "


def test_new_revision_config_is_hashed_and_confirmation_is_gated(tmp_path):
    path = _minimal_config(tmp_path)
    old = re.revision_version(tmp_path)["source_sha256"]
    text = path.read_text(); path.write_text(text + "\n# frozen setting changed\n")
    assert re.revision_version(tmp_path)["source_sha256"] != old
    with pytest.raises(RuntimeError, match="(?i)current-source"):
        re.run_revision(path, tmp_path)
    cfg = yaml.safe_load(text); cfg["split"] = "confirmation"; path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="separately frozen"):
        re.run_revision(path, tmp_path)


def test_em_unknown_marker_and_inner_failure_are_not_misclassified(tmp_path, monkeypatch):
    import ihr.revision_em as em
    seen = []
    def comparison(graph, cfg, rng, **kwargs):
        seen.append((cfg, kwargs)); return {"status": "numeric_error"}
    monkeypatch.setattr(em, "exact_em_compare", comparison)
    config = {"seed": 5, "split": "smoke", "repetitions": 1,
              "scenarios": [{"n": 6, "kappa2": 2, "kappa3": .5}],
              "comparisons": [{"id": "unknown", "fixed_pi": False, "learn_pi": True}], "estimation": {}}
    rows = re._run_em(tmp_path, tmp_path, config, {"source_sha256": "test"}, False)
    assert rows[0]["status"] == "numeric_error"
    assert "fixed_pi" not in seen[0][0] and seen[0][0]["learn_pi"]
    assert "known_pi" not in seen[0][1]


def test_reference_joint_failure_is_saved_without_erasing_main_results(tmp_path, monkeypatch):
    import ihr.revision_sampling as sampling
    def unavailable(*args, **kwargs): raise TimeoutError("reference diagnostic timed out")
    monkeypatch.setattr(sampling, "sample_fixed_joint", unavailable)
    config = {"seed": 711, "split": "smoke", "repetitions": 1,
              "scenarios": [{"n": 6, "kappa2": 2, "kappa3": .5}],
              "perturbations": [{"id": "reference", "kind": "bias", "value": 0}],
              "inference": {"exact_limit": 16, "samples": 10, "time_limit": 10}}
    rows = re._run_sensitivity(tmp_path, tmp_path, config, {"source_sha256": "test"}, False)
    assert len(rows) == 1 and rows[0]["status"] == "ok"
    assert rows[0]["reference_joint_samples"] == 0
    assert rows[0]["quality_status"] == "reference_sampling_warning"
    reference = json.loads(next(tmp_path.glob("instances/*/reference_joint_samples.json")).read_text())
    assert reference["diagnostics"]["error_type"] == "TimeoutError"


def test_partial_sensitivity_resume_refuses_changed_diagnostics(tmp_path):
    config = {"seed": 711, "split": "smoke", "repetitions": 1,
              "scenarios": [{"n": 6, "kappa2": 2, "kappa3": .5}],
              "perturbations": [{"id": "reference", "kind": "bias", "value": 0}],
              "inference": {"exact_limit": 16, "samples": 10, "time_limit": 10}}
    version = {"source_sha256": "test"}
    re._run_sensitivity(tmp_path, tmp_path, config, version, False)
    artifact = next(tmp_path.glob("instances/*/reference/diagnostics.json"))
    artifact.write_text(artifact.read_text() + " ")
    with pytest.raises(ValueError, match="artifact changed"):
        re._run_sensitivity(tmp_path, tmp_path, config, version, True)
