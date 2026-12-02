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
