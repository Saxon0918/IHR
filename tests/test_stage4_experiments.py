import json
import pytest
from ihr.io import write_json,sha256_file
from ihr.stage4_experiments import verify_run,run_stage4


def test_s0_scope_guard(tmp_path):
    config=tmp_path/"config.yaml";config.write_text("experiment: s1_information\nscope: S0-only\n")
    with pytest.raises(ValueError,match="S0 only"):run_stage4(config,tmp_path)


def test_raw_index_tamper_and_unindexed_file(tmp_path):
    write_json(tmp_path/"a.json",{"value":1})
    write_json(tmp_path/"artifact_index.json",{"a.json":sha256_file(tmp_path/"a.json")})
    write_json(tmp_path/"run_manifest.json",{"status":"completed","artifact_index_sha256":sha256_file(tmp_path/"artifact_index.json")})
    assert verify_run(tmp_path)["status"]=="completed"
    (tmp_path/"extra").write_text("x")
    with pytest.raises(ValueError,match="Unindexed"):verify_run(tmp_path)
    (tmp_path/"extra").unlink();(tmp_path/"a.json").write_text("changed")
    with pytest.raises(ValueError,match="Raw output"):verify_run(tmp_path)


def test_registered_archive_is_not_silently_recomputed(tmp_path,monkeypatch):
    from ihr.io import content_hash
    import ihr.stage4_experiments as module
    report=tmp_path/"reports/stage4";report.mkdir(parents=True)
    version={"source_sha256":"abc123abc123abc123"}
    monkeypatch.setattr(module,"stage4_version",lambda root:version)
    for name in ("pytest.log","tests.xml"):(report/name).write_text("test evidence")
    write_json(report/"source_tests.json",{"source_sha256":version["source_sha256"],"status":"passed",
        "counts":{"tests":1,"failures":0,"errors":0,"skipped":0},"pytest_log_sha256":sha256_file(report/"pytest.log"),"junit_sha256":sha256_file(report/"tests.xml")})
    write_json(report/"source_freeze.json",{**version,"source_tests_sha256":sha256_file(report/"source_tests.json")})
    config={"experiment":"s0_validation","scope":"S0-only"};p=tmp_path/"config.yaml";p.write_text("experiment: s0_validation\nscope: S0-only\n")
    run_id=f"stage4_runs/s0_validation/{content_hash(config)[:12]}/{version['source_sha256'][:12]}"
    write_json(report/"results_manifest.json",{"experiments":[{"run_id":run_id}]})
    with pytest.raises(ValueError,match="restore"):
        run_stage4(p,tmp_path)
