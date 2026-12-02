"""Technical historical fixtures only; no new research graphs or fits."""
import csv
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np
import pytest

from ihr.io import content_hash, sha256_file, write_json
import ihr.stage4_history as history


def _csv(path, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,sorted(rows[0]));writer.writeheader();writer.writerows(rows)


def _fixture(root):
    run_id="stage3_runs/d1_core/synthetic/source"
    run=root/run_id;run.mkdir(parents=True)
    rows=[]
    for si,generator in enumerate(("GEN-IID","GEN-CAL")):
        for rep in range(3):
            edges=[(0,1,2),(3,4)] if rep==0 else [(0,1,2),(2,3,4),(5,6)] if rep==1 else [(0,1,2),(3,4,5),(0,6)]
            pairs=sorted({a for edge in edges for a in combinations(edge,2)})
            degrees=[sum(i in pair for pair in pairs) for i in range(7)]
            triangles=sum(all(pair in pairs for pair in combinations(t,2)) for t in combinations(range(7),3))
            stats={"M":len(pairs),"W":sum(d*(d-1)//2 for d in degrees),"T":triangles,
                "mu":sum(degrees)/7,"f2":sum(d*(d-1) for d in degrees)/7,
                "f3":sum(d*(d-1)*(d-2) for d in degrees)/7,"t_star":3*triangles/7}
            graph={"n":7,"edges":pairs};truth={"n":7,"hyperedges":sorted(edges)}
            directory=run/"instances"/f"s{si:03d}-{rep:03d}"
            directory.mkdir(parents=True)
            latent={"generator":generator,"alpha":-2. if si==0 else -2.+rep*.1,
                    "tau":.5,"b":1.,"shared_tau":.5,"shared_b":1.}
            for name,data in (("graph.json",graph),("truth.json",truth),("generator_parameters.json",latent)):
                write_json(directory/name,data)
            meta={"n":7,"tau":.5,"b":1.,"a_n":1.,"generator":generator,"scenario":generator+"-synthetic",
                "scenario_id":si,"replicate":rep,"graph_seed":100+si*10+rep,
                "graph_hash":content_hash(graph),"truth_hash":content_hash(truth),
                "input_files_sha256":{name:sha256_file(directory/name) for name in ("graph.json","truth.json","generator_parameters.json")}}
            write_json(directory/"instance.json",meta)
            rows.append({**meta,**stats,"input_files_sha256":json.dumps(meta["input_files_sha256"]),
                "run_id":run_id,"instance_path":str(directory.relative_to(root)),"experiment":"d1_core",
                "generated_triads":sum(len(e)==3 for e in edges),
                "false_triangles":triangles-sum(len(e)==3 for e in edges)})
    index={str(p.relative_to(run)):sha256_file(p) for p in run.rglob("*") if p.is_file()}
    write_json(run/"artifact_index.json",index)
    write_json(run/"run_manifest.json",{"status":"completed","artifact_index_sha256":sha256_file(run/"artifact_index.json"),"source_sha256":"historical-fixture-source"})
    analysis=root/"reports/stage3/analysis/synthetic"
    _csv(analysis/"data_units.csv",rows)
    for name in history.TABLE_NAMES[1:]:_csv(analysis/name,[{"status":"synthetic-reference-only"}])
    write_json(analysis/"analysis_audit.json",{"output_hashes":{name:sha256_file(analysis/name) for name in history.TABLE_NAMES},"run_counts":[{"source_sha256":"historical-fixture-source"}]})
    config={"historical_analysis":"reports/stage3/analysis/synthetic","expected_graphs":6,
        "expected_iid_graphs":3,"expected_cal_graphs":3,"expected_repetitions_per_group":3,
        "cohort_experiment":"d1_core","absence_fractions":[.1,.3],"triangle_fractions":[.05,.1,.2],
        "rounding":"half-up","quadrature_orders":[8,16],"primary_quadrature_order":16,
        "quadrature_scaled_tolerance":1e-4,"moment_scales":[7,70,5,1000,1,1,5,5,5],
        "bootstrap_draws":3,"covariance_regularization":None,"seed":2026120304}
    return rows,config


def test_half_up_public_marks_match_n100_n300_and_exact_half_tie():
    assert history.rounded_marks(100,{})==([10,30],[5,10,19])
    assert history.rounded_marks(300,{})==([30,90],[15,30,59])
    assert history.rounded_marks(6,{})[0][0]==1  # .1*5=.5 rounds up, not bankers rounding.


def test_full_technical_history_pipeline_preserves_references_candidates_and_cal_separation(tmp_path):
    _,config=_fixture(tmp_path)
    out=tmp_path/"technical-output"
    result=history.run_history(tmp_path,out,config,{"source_sha256":"technical-current-source"})
    assert result["status"]=="completed" and len(result["records"])==6
    assert result["summary"]["historical_graphs_verified"]==6
    assert result["summary"]["new_independent_graphs"]==0
    refs=json.loads((out/"population_references.json").read_text())
    for row in result["records"]:
        assert len(row["observed_moments"])==9
        assert max(row["input_audit"]["old_moment_absolute_errors"].values())==0
        assert row["input_audit"]["projection_equal"]
        evaluation=row["evaluation"]
        assert np.asarray(evaluation["true"])+evaluation["false"]==pytest.approx(evaluation["total"])
        assert all(x is None or 0<=x<=1+1e-12 for x in evaluation["true_retention"])
        reference=refs[row["group_id"]]
        if row["generator"]=="GEN-CAL":
            assert reference["status"]=="not_applicable_calibration_generator" and reference["jacobian"] is None
        else:
            assert np.asarray(reference["jacobian"]).shape==(9,3)
            assert reference["formula_C"]["ms"]==[0,*row["triangle_ms"]]
    assert (out/"information_summary.csv").exists() and (out/"mass_summary.csv").exists()
    assert len(list((out/"history_instances").glob("*/candidate_evaluation.json")))==6


def test_tampered_input_is_saved_as_failed_without_summary_secondary_exception(tmp_path,monkeypatch):
    rows,config=_fixture(tmp_path)
    (tmp_path/rows[0]["instance_path"]/"graph.json").write_text("changed")
    import ihr.stage4_history_summary as summary
    monkeypatch.setattr(summary,"summarize_history",lambda *args:pytest.fail("Failed inputs must not reach summary"))
    result=history.run_history(tmp_path,tmp_path/"technical-output",config,{"source_sha256":"technical-current-source"})
    assert result["status"]=="failed" and result["summary"]["failed_graphs"]==1
    assert result["records"][0]["status"]=="failed" and "checksum mismatch" in result["records"][0]["error"]
    assert (tmp_path/"technical-output/history_records.json").exists()


def test_table_hash_and_condition_count_not_silently_relaxed(tmp_path):
    _,config=_fixture(tmp_path)
    with pytest.raises(ValueError,match="replication count"):
        history.read_historical_tables(tmp_path,{**config,"expected_repetitions_per_group":20})
    path=tmp_path/config["historical_analysis"]/"parameter_summary.csv"
    path.write_text("changed")
    with pytest.raises(ValueError,match="table checksum"):
        history.read_historical_tables(tmp_path,config)


def test_zero_tau_uses_independent_variance_coordinate_and_richardson_metadata():
    record={"generator":"GEN-IID","n":7,"tau":0.,"b":1.,"oracle_population_alpha":-2.,
            "absence_ms":[1,2],"triangle_ms":[0,1,2]}
    config={"quadrature_orders":[8,16],"primary_quadrature_order":16}
    result=history.population_reference(record,config)
    assert "v=tau^2" in result["coordinates"][1]
    p=1/(1+math.exp(2));pi=1/math.comb(6,2)
    independent_mu_derivative=6*(1-pi)**5*p*(1-p)*(1-2*p)
    assert result["jacobian"][0,1]==pytest.approx(independent_mu_derivative,rel=1e-7,abs=1e-9)
    audit=result["by_order"]["16"]["variance_coordinate_audit"]
    assert audit["h"]==1e-4 and audit["h_half"]==5e-5
    assert not audit["is_boundary_risk_theorem"]


def test_quadrature_warning_fails_s0_without_dropping_records(tmp_path,monkeypatch):
    _,config=_fixture(tmp_path)
    original=history.population_reference
    def force_warning(record,settings):
        result=original(record,settings)
        if record["generator"]=="GEN-IID":result["quadrature_warning"]=True
        return result
    monkeypatch.setattr(history,"population_reference",force_warning)
    result=history.run_history(tmp_path,tmp_path/"technical-output",config,{"source_sha256":"technical-current-source"})
    assert result["status"]=="failed"
    assert result["summary"]["quadrature_warning_groups"]==1
    assert len(result["records"])==6 and all(row["status"]=="ok" for row in result["records"])
