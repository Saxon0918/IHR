from concurrent.futures import ThreadPoolExecutor
import json

import pytest
import yaml

from ihr.io import write_json, sha256_file, content_hash
import ihr.stage4_s2_experiments as e


def _freeze(root):
    report = root/"reports/stage4/s2"; report.mkdir(parents=True)
    (report/"pytest.log").write_text("one technical test passed\n")
    (report/"tests.xml").write_text('<testsuites><testsuite tests="1" failures="0" errors="0" skipped="0"/></testsuites>')
    tests = {"status": "passed", "source_sha256": "test-source", "counts": {"tests": 1, "failures": 0, "errors": 0, "skipped": 0},
        "pytest_log_sha256": sha256_file(report/"pytest.log"), "junit_sha256": sha256_file(report/"tests.xml")}
    write_json(report/"source_tests.json", tests)
    write_json(report/"source_freeze.json", {"source_sha256": "test-source", "code_commit": "test-commit",
        "source_tests_sha256": sha256_file(report/"source_tests.json"),
        "allowed_config_hashes": {"technical.yaml": content_hash({"scope": "S2-only", "experiment": "s2a_validation"})}})
    return report


def test_closed_phase_integrity_and_frozen_cache(tmp_path, monkeypatch):
    report = _freeze(tmp_path)
    version = {"source_sha256": "test-source", "source_files": {}, "code_commit": "test-commit"}
    monkeypatch.setattr(e, "s2_version", lambda _: version)
    monkeypatch.setattr(e, "environment", lambda: {"technical_mock": True})
    import ihr.stage4_s2_validation as validation
    calls = []
    def fake(cfg):
        calls.append(cfg)
        return {"status": "passed", "gate_A_mathematical_harness_passed": True}
    monkeypatch.setattr(validation, "run_validation", fake)
    cfg = tmp_path/"a.yaml"; cfg.write_text(yaml.safe_dump({"scope": "S2-only", "experiment": "s2a_validation"}))
    run = e.run_s2(cfg, tmp_path)
    assert e.run_s2(cfg, tmp_path) == run and len(calls) == 1
    assert (run/"test_evidence/tests.xml").read_bytes() == (report/"tests.xml").read_bytes()
    assert e.find_s2_run(tmp_path, "s2a_validation", "test-source")[1]["status"] == "passed"
    cfg.write_text(yaml.safe_dump({"scope": "S2-only", "experiment": "s2a_validation", "seed": 999}))
    with pytest.raises(ValueError, match="not in the frozen configuration"): e.run_s2(cfg, tmp_path)
    cfg.write_text(yaml.safe_dump({"scope": "S2-only", "experiment": "s2a_validation"}))
    (run/"summary.json").write_text("{}")
    with pytest.raises(ValueError, match="Raw output changed"): e.run_s2(cfg, tmp_path)


def test_source_regression_tamper_blocks_study(tmp_path):
    report = _freeze(tmp_path)
    with pytest.raises(ValueError, match="changed after"): e.verify_frozen_source(tmp_path, {"source_sha256": "other"})
    (report/"pytest.log").write_text("tampered")
    with pytest.raises(ValueError, match="regression log changed"):
        e.verify_frozen_source(tmp_path, {"source_sha256": "test-source"})


def test_separate_holdout_authorization_cannot_be_config_switch(tmp_path):
    cfg = tmp_path/"e.yaml"; cfg.write_text(yaml.safe_dump({"scope": "S2-only", "experiment": "s2e_holdout", "separately_authorized": True}))
    with pytest.raises(ValueError, match="separate human authorization"): e.run_s2(cfg, tmp_path)
    assert not (tmp_path/"stage4_s2_runs").exists()


def test_gate_c_cannot_be_replaced_by_explanation(tmp_path, monkeypatch):
    def predecessor(root, name, source):
        if name == "s2a_validation": return tmp_path, {"status": "passed", "gate_A_mathematical_harness_passed": True}
        if name == "s2b_geometry": return tmp_path, {"gate_B": "supported", "per_candidate": {"EXT5-C10": {"status": "supported"}}}
        return tmp_path, {"Gate_C_statistical_screen_passed": False, "mechanism_explanation": "local advantage vanished"}
    monkeypatch.setattr(e, "find_s2_run", predecessor)
    with pytest.raises(ValueError, match="actual nonlinear improvement"):
        e.check_phase_gate(tmp_path, "s2d_development", {"source_sha256": "x"})


def test_candidate_pause_stays_visible_in_oracle_admission(tmp_path, monkeypatch):
    b = {"gate_B": "needs_review", "per_candidate": {"EXT3-C10": {"status": "needs_review"}, "EXT5-C10": {"status": "supported"}}}
    monkeypatch.setattr(e, "find_s2_run", lambda root, name, source: (tmp_path,
        {"status": "passed", "gate_A_mathematical_harness_passed": True} if name == "s2a_validation" else b))
    admission = e.check_phase_gate(tmp_path, "s2c_oracle", {"source_sha256": "x"})
    assert admission["gate_B"] == "needs_review"
    assert admission["per_candidate"]["EXT3-C10"]["status"] == "needs_review"


def test_concurrent_phases_do_not_lose_registration(tmp_path):
    path = tmp_path/"results_manifest.json"
    rows = [{"run_id": f"run-{i}", "status": "completed", "source": "technical"} for i in range(20)]
    with ThreadPoolExecutor(4) as pool: list(pool.map(lambda r: e.register_s2_manifest(path, r), rows))
    registry = json.loads(path.read_text())
    assert len(registry["experiments"]) == 20
    e.register_s2_manifest(path, rows[0])
    with pytest.raises(ValueError, match="Conflicting"): e.register_s2_manifest(path, {**rows[0], "status": "failed"})
