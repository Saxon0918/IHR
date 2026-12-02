"""Technical synthetic matrices verify frozen-weight orchestration only."""
import json
from pathlib import Path
import numpy as np

from ihr.io import write_json,sha256_file
from ihr.stage4_s1_experiments import save_gzip
from ihr.stage4_s1_contrasts import fit_frozen_contrast,MOMENT_SETS
import ihr.stage4_s1_holdout as module


def test_holdout_never_refits_and_marks_primary_interval(tmp_path,monkeypatch):
    B=tmp_path/"B";B.mkdir();sid="aabbccdd00000000"
    s={"id":sid,"n":100,"alpha":-5.,"tau":1.5,"b":1.,"a_n":5.,"lambda3":100/3}
    rng=np.random.default_rng(7);J=rng.normal(size=(9,3));fits={}
    for name in ("RE3","EXT5-C10"):
        label=f"RAW|{name}|R500|batch0"
        f=fit_frozen_contrast(J,np.eye(9),MOMENT_SETS[name],covariance_method="RAW",calibration_R=500,moment_set=name,calibration_hash="technical")
        f["batch"]=0;fits[label]=f
    save_gzip(B/"weights.json.gz",{"fits":fits})
    plan={sid:{"scenario":s,"evaluation":{"directory":"eval"},"calibration":[{"weights":"weights.json.gz","weights_sha256":sha256_file(B/"weights.json.gz")} ]}}
    write_json(B/"core_plan.json",plan);write_json(B/"population_references.json",{sid:{"values":[0]*9}})
    write_json(B/"insertion_audit.json",{})
    X=rng.normal(size=(200,9));evals={"X":X,"N3":rng.binomial(161700,1/4851,200),"evaluation_hash":"technical-eval"}
    monkeypatch.setattr(module,"find_run",lambda *args:B);monkeypatch.setattr(module,"load_series",lambda path:evals)
    config={"seed":4,"bootstrap_draws":30,"descriptive_confidence":.95,"primary_confidence":.975,"primary_ratio_max":.8}
    result=module.run_holdout(tmp_path,tmp_path/"out",config,{"source_sha256":"technical"})
    assert result["status"]=="completed" and not result["calibration_weights_retrained_on_evaluation"]
    assert len(result["primary_comparisons"])==1 and result["primary_comparisons"][0]["confidence"]==.975
    assert result["primary_comparisons"][0]["primary"] is True
    assert not result["gate_B_eligible_for_S1e"]  # incomplete technical fixture, not 12 study scenes
    assert (tmp_path/"out/primary_comparisons.csv").exists()
