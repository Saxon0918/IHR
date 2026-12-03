import gzip
import json
import math
import time

import numpy as np
import pytest

from ihr.data import Graph
from ihr.io import content_hash,sha256_file,write_json
from ihr.stage3_types import SharedEstimate
import ihr.stage4_s2_oracle as oracle


def fixture_sources(tmp_path):
    root=tmp_path/"repository";B=root/"stage4_s1_runs/s1b_covariance/frozen/study";B.mkdir(parents=True)
    plan={};index={}
    for n in (100,300):
        graph=Graph(n,[(0,1),(0,2),(1,2),(3,4)]);X=oracle.observed_statistics(graph)
        for tau in (0.,.5,1.5):
            for b in (0.,1.):
                sid=content_hash([n,tau,b])[:16]
                s={"n":n,"tau":tau,"b":b,"alpha":1.-math.log(n-1),"a_n":5.,"id":sid,"lambda3":n*b/3}
                ev=f"series/ev-{sid}";cal=f"series/cal-{sid}"
                original={"role":"EVAL","replicate":0,"scenario":s,"graph":{"n":n,"edges":sorted(graph.edges)},
                    "truth":{"n":n,"hyperedges":sorted(graph.edges)},"observed_moments":X,"N3":0,
                    "graph_hash":content_hash({"n":n,"edges":sorted(graph.edges)}),"truth_hash":"preserved-truth",
                    "generation":{"seed":10,"N3":0}}
                record=f"{ev}/records/00000.json.gz";oracle._save(B/record,original);index[record]=sha256_file(B/record)
                ev_manifest=f"{ev}/series_manifest.json"
                write_json(B/ev_manifest,{"role":"EVAL","R":200,"files":{"records/00000.json.gz":index[record]}})
                index[ev_manifest]=sha256_file(B/ev_manifest)
                cal_manifest=f"{cal}/series_manifest.json";write_json(B/cal_manifest,{"role":"CAL","R":500})
                index[cal_manifest]=sha256_file(B/cal_manifest)
                parent=np.diag(oracle.SCALES**2);fits={}
                for name in ("RE3","RE4","EXT3-C10","EXT5-C10"):
                    fits[name]={"moment_set":name,"covariance_method":"RAW","calibration_R":500,"batch":0,
                        "calibration_covariance":parent,"weights":np.zeros(9),"weight_hash":content_hash([sid,name])}
                weights=f"calibrations/{sid}/calibration_result.json.gz";oracle._save(B/weights,{"fits":fits})
                index[weights]=sha256_file(B/weights)
                plan[sid]={"scenario":s,"calibration":[{"batch":0,"series":f"cal-{sid}","directory":cal,
                    "weights":weights,"weights_sha256":index[weights]}],"evaluation":{"directory":ev}}
    write_json(B/"core_plan.json",plan);index["core_plan.json"]=sha256_file(B/"core_plan.json")
    write_json(B/"artifact_index.json",index)
    manifest={"source_sha256":"S1-study-frozen","artifact_index_sha256":sha256_file(B/"artifact_index.json"),
        "experiment":"s1b_covariance","status":"completed"}
    write_json(B/"run_manifest.json",manifest)
    write_json(root/"reports/stage4/s1/results_manifest.json",{"experiments":[{
        "experiment":"s1b_covariance","status":"completed","run_id":str(B.relative_to(root))}]})
    return root,B


def mock_numerics(monkeypatch):
    calls=[];grid_calls=[];J=np.random.default_rng(541).normal(size=(9,3))*oracle.SCALES[:,None]
    def population(n,theta,name,Q=64,jacobian=True):
        ix=list(oracle.MOMENT_SETS[name]);theta=np.asarray(theta)
        return {"values":(J@theta)[ix],"jacobian":J[ix],"scales":oracle.SCALES[ix],"Q":Q,"status":"ok"}
    def result(n,theta,name):
        c,v,b=map(float,theta)
        return {"theta":np.asarray(theta),"estimate":{"c":c,"v":v,"b":b,"alpha":c-math.log(n-1),"tau":math.sqrt(v),"a":4.},
            "legal_output":True,"objective":.2,"status":"ok","moment_set":name,
            "kkt":{"status":"ok","projected_gradient_inf":0.},"candidates":[{"theta":theta,"source":"public_start"}],
            "quadrature_audit":{"complete":True},"resources":{"population_calls":1,"wall_seconds":.001}}
    def solve(n,observed,name,weight=None,starts=None,public_config=None,**kw):
        calls.append({"n":n,"name":name,"weight":weight,"starts":starts,"cfg":public_config,**kw})
        theta=np.array([0.,.5,.8 if weight is not None else .4])
        if kw.get("oracle_start"):theta=np.asarray(starts[0]).copy()
        for key,value in (kw.get("fixed_coordinates") or {}).items():theta[{"c":0,"v":1,"b":2}[key]]=value
        return result(n,theta,name)
    def profile(n,observed,public_config=None,**kw):
        assert np.asarray(observed).shape==(3,)
        calls.append({"n":n,"name":"EXT3-C10","cfg":public_config,**kw})
        return result(n,[0.,.5,.4],"EXT3-C10")
    def legacy(graph,config,rng):
        assert not any(k in config for k in ("scenario","true_b","true_N3","U","rho"))
        assert config["time_limit"]==30
        calls.append({"name":"B0","cfg":config})
        return SharedEstimate(graph.n,-math.log(graph.n-1),math.sqrt(.5),.4,4.,"MOM-RE3",
            diagnostics={"status":"ok","objective":.2,"wall_seconds":.001,"initializations":[],
                "joint_stationarity":{"projected_gradient_inf_norm":0.}})
    def grid(n,config):
        grid_calls.append(n);return [{"theta":[0.,.5,.4],"values":(J@[0.,.5,.4]).tolist(),"source":"fixed_public_grid"}]
    monkeypatch.setattr(oracle,"population_selected_moments",population)
    monkeypatch.setattr(oracle,"solve_box_minimum_distance",solve);monkeypatch.setattr(oracle,"solve_ext3_profile",profile)
    monkeypatch.setattr(oracle,"fit_pooled_moments",legacy);monkeypatch.setattr(oracle,"public_start_grid",grid)
    return calls,grid_calls


def load(path):
    with gzip.open(path,"rt") as stream:return json.load(stream)


def test_oracle_runner_mock_full_scope_cal_only_weights_and_resume(tmp_path,monkeypatch):
    root,B=fixture_sources(tmp_path);calls,grids=mock_numerics(monkeypatch)
    output=tmp_path/"S2c";config={"first_evaluation_graphs":1,"workers":1,"phase_wall_budget_seconds":3600,
        "bootstrap_draws":20,"oracle_start_graphs":1,"restricted_graphs":1,"seed":100}
    summary=oracle.run_oracle(root,output,config,{"source_sha256":"S2-frozen"})
    assert summary["status"]=="completed" and summary["planned_graphs"]==12
    assert summary["main_fits_planned"]==84 and summary["main_fits_attempted"]==84
    assert summary["extra_oracle_fits_attempted"]==10 # two strong-positive graphs: start + four restricted
    assert summary["new_independent_graphs"]==0 and not summary["is_independent_performance_validation"]
    assert not summary["covariance_estimated_from_EVAL"] and not summary["primary_fits_received_true_initialization"]
    assert grids==[100,300]
    starts=[c for c in calls if c.get("oracle_start")]
    assert len(starts)==2 and all(c["starts"][0][2]==1 and c["starts"][0][1]==2.25 for c in starts)
    restricted=[c for c in calls if c.get("fixed_coordinates")]
    assert len(restricted)==8 and all(c["fixed_coordinates"]["v"]==2.25 for c in restricted)
    ordinary=[c for c in calls if "starts" in c and not c.get("oracle_start")]
    assert all(c["starts"] is None for c in ordinary)
    assert all("scenario" not in c.get("cfg",{}) for c in calls)
    checkpoints=list((output/"graphs").glob("*/*.json.gz"));assert len(checkpoints)==12
    original_hashes={str(p):sha256_file(p) for p in checkpoints};example=load(checkpoints[0])
    assert example["calibration_source"]["role"]=="CAL" and example["calibration_source"]["R"]==500
    assert example["original_record"]["truth"]["hyperedges"]
    assert set(example["fits"])==set(oracle.METHODS)
    assert all(f["oracle_postfit_diagnostic"]["exact_decomposition"]["identity_max_error"]<1e-10 for f in example["fits"].values())
    assert example["oracle_weights"]["EXT5-C10"]["W"]==pytest.approx(np.eye(5))
    assert summary["primary_supported_scenes"]==2 and summary["Gate_C_statistical_screen_passed"]
    assert not summary["S2d_automatically_authorized"]
    count=len(calls);again=oracle.run_oracle(root,output,config,{"source_sha256":"S2-frozen"})
    assert again["checkpoints_resumed"]==12 and len(calls)==count and grids==[100,300]
    assert {str(p):sha256_file(p) for p in checkpoints}==original_hashes
    with pytest.raises(oracle.OracleInputIntegrityError,match="different source/config/input"):
        oracle.run_oracle(root,output,{**config,"bootstrap_draws":21},{"source_sha256":"S2-frozen"})
    assert {str(p):sha256_file(p) for p in checkpoints}==original_hashes


def test_oracle_weight_keeps_rank_failure_and_original_units():
    S=np.diag(oracle.SCALES**2)
    out=oracle._oracle_weight(S,"EXT5-C10",1e-10)
    assert out["W"]==pytest.approx(np.eye(5)) and not out["regularization_used"]
    S[4,4]=0;bad=oracle._oracle_weight(S,"EXT5-C10",1e-10)
    assert bad["status"]=="covariance_not_positive_definite" and bad["W"] is None


def test_missing_outputs_remain_in_full_loss_denominator_and_gate_sensitivity():
    rows=[];s={"n":100,"alpha":-4.,"tau":1.5,"b":1.,"id":"scene"}
    for method in oracle.METHODS:
        for rep in range(3):
            missing=method=="S2-ORACLE-W" and rep==1
            error=None if missing else (.1 if method=="S2-ORACLE-W" else .5)
            rows.append({"method":method,"replicate":rep,"legal_output":not missing,"b_error":error,"fit_status":"failed" if missing else "ok"})
    index=np.random.default_rng(4).integers(3,size=(100,3))
    risk,pairs=oracle._risk(rows,s,3,index,np.array([-8.,0.,0.]),np.array([5.,6.25,4.]))
    result=next(r for r in risk if r["method"]=="S2-ORACLE-W")
    assert result["planned"]==3 and result["defined"]==2 and result["mae"] is None
    assert result["mae_on_defined_subset"]==pytest.approx(.1)
    assert result["mae_lower"]==pytest.approx(.2/3) and result["mae_upper"]==pytest.approx(3.2/3)
    comparison=next(r for r in pairs if r["method"]=="S2-ORACLE-W")
    assert comparison["mae_difference"] is None and comparison["mae_difference_interval"]["high"]>0
    assert comparison["missing_outputs_use_public_range_loss_sensitivity"]
    # Literal loss possibilities: the missing new output has loss in [0,3],
    # while every baseline loss is .5. Different ends must use different laws.
    new_best=np.array([.1,0.,.1]);new_worst=np.array([.1,3.,.1])
    expected_low=float(np.quantile(new_best[index].mean(1)/.5,.025))
    expected_high=float(np.quantile(new_worst[index].mean(1)/.5,.975))
    assert comparison["mae_ratio_interval"]["low"]==pytest.approx(expected_low)
    assert comparison["mae_ratio_interval"]["high"]==pytest.approx(expected_high)
    assert comparison["mae_ratio_interval"]["low"]<comparison["mae_ratio_upper"]


def test_graph_worker_checkpoint_rejects_changed_input_before_resuming(tmp_path):
    path=tmp_path/"checkpoint.json.gz"
    oracle._save(path,{"fingerprint":"old"})
    with pytest.raises(oracle.OracleInputIntegrityError,match="different source/config/input"):
        oracle._run_graph({"checkpoint":str(path),"fingerprint":"new"})


def test_spawn_workers_can_resume_independent_graph_checkpoints_without_fitting(tmp_path):
    jobs=[]
    for rep in range(2):
        path=tmp_path/f"{rep}.json.gz";fingerprint=f"same-source-{rep}"
        oracle._save(path,{"fingerprint":fingerprint,"scenario":{"id":"technical"},"replicate":rep,
            "rows":[],"diagnostic_rows":[],"main_fit_attempts":0,"extra_fit_attempts":0,"worker_wall_seconds":.1,"status":"complete"})
        jobs.append({"checkpoint":str(path),"fingerprint":fingerprint})
    completed,not_run=oracle._run_jobs(jobs,2,time.monotonic()+30)
    assert not not_run and len(completed)==2
    assert all(row["resumed"] and row["main_fit_attempts"]==0 for row in completed)
