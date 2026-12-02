import json
from pathlib import Path

import pytest

import ihr.stage3_validation as validation


def _technical_config():
    return {"experiment":"d0_validation","seed":20261202031,"seed_namespace":30,"split":"validation",
        "monte_carlo_repetitions":3,"monte_carlo_scenarios":[{"id":"technical","generator":"GEN-IID",
        "n":5,"a_n":1.,"tau":.5,"b":.3}],"quadrature_orders":[16,32],"formula_absolute_tolerance":1e-10}


def test_independent_numerical_trace_uniform_covariance_boundaries_and_gradient():
    report=validation.numerical_identity_checks(_technical_config())
    assert report["status"]=="passed"
    names={r["check"] for r in report["checks"]}
    assert {"direct_triple_vs_trace","tau_zero_old_uniform_moments","pure_dyad_shared_node_covariance",
            "exact_probability_boundary","analytic_moment_jacobian"}<=names


def test_exact_driver_checks_three_settings_each_n3_n4(monkeypatch):
    import ihr.cavity_inference as cavity
    calls=[]
    def fake(n,alpha,pi,effects,weights,config):
        calls.append((n,pi,effects))
        return {"status":"passed","population_moments":validation.population_moments_discrete(
            n,alpha,effects,weights,pi*(n-1)*(n-2)/2).tolist(),
            "max_cavity_error":0.,"max_rb_error":0.,"max_conditional_error":0.,"normalization_error":0.}
    monkeypatch.setattr(cavity,"validate_exact_case",fake)
    result=validation.exact_identity_checks(_technical_config())
    assert result["status"]=="passed" and len(calls)==6
    assert sum(n==3 for n,_,_ in calls)==3 and sum(n==4 for n,_,_ in calls)==3
    assert any(pi==0 for _,pi,_ in calls) and any(len(e)==1 for _,_,e in calls)


def test_real_exact_reference_driver_all_supported_small_graphs():
    result=validation.exact_identity_checks(_technical_config())
    assert result["status"]=="passed" and len(result["checks"])==6
    assert sum(r["reference"]["positive_probability_graphs"] for r in result["checks"])==216


def test_original_objective_and_zero_gradient_driver_all_small_graphs():
    report=validation.old_objective_checks(_technical_config())
    assert report["status"]=="passed" and len(report["checks"])==216
    assert not report["global_optimum_certified"] and not report["profile_envelope_verified"]


def test_mc_artifacts_resume_ci_and_no_automatic_gate(tmp_path,monkeypatch):
    for name in ("exact_identity_checks","numerical_identity_checks","old_objective_checks"):
        monkeypatch.setattr(validation,name,lambda config:{"status":"passed","checks":[]})
    actual=validation.generate_random_effects_instance;calls=[]
    def counted(spec,seed):
        calls.append(seed);return actual(spec,seed)
    monkeypatch.setattr(validation,"generate_random_effects_instance",counted)
    config=_technical_config();directory=tmp_path/"validation_run"
    first=validation.run_validation(config,tmp_path,directory)
    assert first["status"]=="completed" and len(first["records"])==3 and len(set(calls))==3
    assert first["valid_independent_graphs"]==3 and first["fit_records"]==0
    assert first["g0_gate_written"] is False and first["g0_approved"] is False
    assert not list(tmp_path.rglob("g0_gate.json"))
    assert len(first["monte_carlo_summaries"])==4
    for row in first["monte_carlo_summaries"]:
        assert row["family_tests"]==4 and row["family_confidence_target"]==.99
        assert row["ci_lower"]<=row["empirical_mean"]<=row["ci_upper"]
        assert row["finite_sample_simultaneous_coverage_guaranteed"] is False
    again=validation.run_validation(config,tmp_path,directory)
    assert len(calls)==3 and again["records"]==first["records"]
    record=first["records"][0]
    assert record["record_sha256"]
    cached_record=directory/"mc_instances/s000-0000/record.json"
    original=cached_record.read_bytes()
    cached_record.write_bytes(original+b"\n")
    refused_record=validation.run_validation(config,tmp_path,directory)
    assert "record hash mismatch" in refused_record["monte_carlo_failure"]["error_reason"]
    cached_record.write_bytes(original)
    graph=directory/"mc_instances/s000-0000/graph.json"
    graph.write_text(graph.read_text()+" ")
    refused=validation.run_validation(config,tmp_path,directory)
    assert refused["status"]=="failed" and "artifact changed" in refused["monte_carlo_failure"]["error_reason"]


def test_math_failure_prevents_mc_and_is_saved(tmp_path,monkeypatch):
    monkeypatch.setattr(validation,"exact_identity_checks",lambda config:{"status":"failed"})
    for name in ("numerical_identity_checks","old_objective_checks"):
        monkeypatch.setattr(validation,name,lambda config:{"status":"passed"})
    monkeypatch.setattr(validation,"generate_random_effects_instance",lambda *args:pytest.fail("MC launched after a formula failure"))
    result=validation.run_validation(_technical_config(),tmp_path,tmp_path/"out")
    assert result["status"]=="failed" and result["records"]==[]
    assert "Deterministic" in result["monte_carlo_skipped_reason"]
    assert json.loads((tmp_path/"out/validation.json").read_text())["g0_approved"] is False
