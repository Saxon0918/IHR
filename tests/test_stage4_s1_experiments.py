import numpy as np
import pytest
from ihr.stage4_s1_experiments import generate_series,load_series,scenario,seed_for,run_s1


def test_roles_seeds_and_compressed_series_integrity(tmp_path):
    s=scenario(8,.5,1);cfg={"seed":20261203051};v={"source_sha256":"technical-fixture"}
    assert seed_for(cfg["seed"],s,"CAL",0)!=seed_for(cfg["seed"],s,"EVAL",0)
    data=generate_series(tmp_path,s,"CAL",3,cfg,v,smoke_prefix_R=2)
    assert data["X"].shape==(3,9) and len(set(data["seeds"]))==3
    assert data["role"]=="CAL" and data["R"]==3
    cached=generate_series(tmp_path,s,"CAL",3,cfg,v)
    np.testing.assert_array_equal(data["X"],cached["X"])
    from pathlib import Path
    p=Path(data["directory"])/"records/00000.json.gz";p.write_bytes(b"changed")
    with pytest.raises(ValueError,match="checksum"):load_series(data["directory"])


def test_s1_scope_guard(tmp_path):
    p=tmp_path/"s2.yaml";p.write_text("scope: S1-only\nexperiment: s2_gmm\n")
    with pytest.raises(ValueError,match="Only S1"):run_s1(p,tmp_path)


def test_supplied_historical_bound_warning_is_real():
    from pathlib import Path
    from ihr.stage4_s1_experiments import audit_historical_bounds
    root=Path(__file__).resolve().parents[1]
    result=audit_historical_bounds(root)
    assert result["internal_rows"]==42 and result["internal_violations"]==5
    assert all(not r["information_clipped"] for r in result["rows"])


def test_concurrent_completed_phases_do_not_lose_registry_entries(tmp_path):
    import json
    from concurrent.futures import ThreadPoolExecutor
    from ihr.stage4_s1_experiments import register_s1_manifest
    path=tmp_path/"results_manifest.json"
    manifests=[{"run_id":str(i),"status":"completed"} for i in range(24)]
    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(lambda row:register_s1_manifest(path,row),manifests))
    result=json.loads(path.read_text())
    assert {r["run_id"] for r in result["experiments"]}=={str(i) for i in range(24)}
    register_s1_manifest(path,manifests[0])
    assert len(json.loads(path.read_text())["experiments"])==24


def test_registry_refuses_different_completed_manifest(tmp_path):
    from ihr.stage4_s1_experiments import register_s1_manifest
    path=tmp_path/"registry.json"
    register_s1_manifest(path,{"run_id":"x","status":"completed","source":"old"})
    with pytest.raises(ValueError,match="no overwrite"):
        register_s1_manifest(path,{"run_id":"x","status":"completed","source":"changed"})
