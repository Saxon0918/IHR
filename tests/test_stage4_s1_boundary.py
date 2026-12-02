import csv
import gzip
import json
import math

import numpy as np
import pytest

from ihr.io import content_hash,sha256_file,write_json
import ihr.stage4_s1_boundary as boundary
from ihr.stage4_s1_simulation import SCALES


def test_frozen_grid_and_stable_mixture_upper():
    config={"lambda3":[0,.1,.25,.5,1,2,5],"fixed_b":[.1,.25,.5,1],
        "critical_lambda":[0,1,5],"critical_lambda_R":300,"direct_R":100}
    for n in (100,300):
        grid=boundary.boundary_grid(n,config)
        assert len(grid)==11 and grid[0]["b"]==0
        assert sum(p["planned_direct_R"]==300 for p in grid)==3
    assert next(p for p in boundary.boundary_grid(100,config) if p["b"]==.1)["stratified_target"]
    assert not next(p for p in boundary.boundary_grid(300,config) if p["b"]==.1)["stratified_target"]
    assert boundary.mixture_power_upper(300,0)["power_upper"]==pytest.approx(.05)
    assert boundary.mixture_power_upper(3,1)["power_upper"]==1
    exact=1-.95*(1-.01/math.comb(299,2))**math.comb(300,3)
    assert boundary.mixture_power_upper(300,.01)["power_upper"]==pytest.approx(exact,rel=2e-10)
    assert not boundary.mixture_power_upper(300,.01)["is_actual_COND_power"]


def test_cross_anchor_risk_keeps_linear_rule_and_count_permissions():
    J=np.eye(3);w=[0.,0.,1.];X=np.array([[0.,0.,.1],[0.,0.,.3],[0.,0.,.8]])
    series={"X":X,"N3":np.array([0,1,0]),"evaluation_hash":"independent"}
    ref={"jacobian":J,"values":[0.,0.,.4]};anchor_ref={"values":[0.,0.,0.]}
    fits={"RE3":{"weights":w,"status":"ok","weight_hash":"unchanged"}}
    s={"n":3,"alpha":-3.,"tau":1.5,"b":.4}
    result,rows=boundary._risk(s,series,ref,0.,anchor_ref,fits,{"bootstrap_draws":0},6)
    method=result["methods"]["RE3"]
    assert method["analytic_bias"]==pytest.approx(0.)
    assert method["current_target_response"]==1
    assert "residual_errors" not in method
    assert method["linear_outputs"]==pytest.approx(X[:,2])
    assert method["weights_unchanged"] and fits["RE3"]["weight_hash"]=="unchanged"
    assert rows[0]["clipped_mse"]==pytest.approx(np.mean((X[:,2]-.4)**2))


def load(path):
    with gzip.open(path,"rt") as stream:return json.load(stream)


def test_boundary_small_technical_fixture_records_reuse_and_conditional_roles(tmp_path,monkeypatch):
    # Synthetic moment rows test orchestration only; no graph study is run.
    B=tmp_path/"frozen_B";B.mkdir();output=tmp_path/"D"
    J=np.random.default_rng(40).normal(size=(9,3))*SCALES[:,None]
    base=np.arange(9.)*SCALES;store={};calls=[];eval_calls=[]
    def scenario(n,tau,b):
        return {"n":n,"tau":float(tau),"b":float(b),"alpha":-3.,"id":content_hash([n,tau,b])[:16]}
    def reference(n,alpha,tau,b):
        values=base+J[:,0]*(alpha+3)+J[:,1]*(tau-1.5)+J[:,2]*b
        true=b*np.array([1.,.7,.5,.2]);false=np.array([1.,.5,.3,.1])
        return {"n":n,"alpha":alpha,"tau":tau,"b":b,"status":"ok","values":values,
            "jacobian":J,"coordinates":["alpha","tau","b"],
            "formula_C":{"ms":[0,5,10,20],"true":true,"false":false,"total":true+false}}
    def make(s,role,R,batch=0,fixed_count=None,tail=None):
        rng=np.random.default_rng(int(content_hash([s,role,batch])[:12],16));n=s["n"]
        counts=(np.full(R,fixed_count) if fixed_count is not None else
            tail+1+rng.integers(2,size=R) if tail is not None else rng.binomial(math.comb(n,3),s["b"]/math.comb(n-1,2),size=R))
        count_mass=3*counts/n;X=base+count_mass[:,None]*J[:,2]+rng.normal(size=(R,9))*SCALES
        true=count_mass[:,None]*[1.,.7,.5,.2];false=rng.uniform(.01,1,size=(R,4))
        key=content_hash([s,role,R,batch,fixed_count,tail])[:16]
        return {"id":key,"scenario":s,"role":role,"R":R,"batch":batch,"X":X,"N3":counts,
            "mass_total":true+false,"mass_true":true,"mass_false":false,"seeds":np.arange(R)+int(key[:6],16),
            "graph_hashes":np.array([f"g{key}{r}" for r in range(R)]),"truth_hashes":np.array([f"h{key}{r}" for r in range(R)]),
            "directory":f"synthetic/{key}","matrix_sha256":key,"evaluation_hash":key,"source_sha256":"frozen"}
    plan={};refs={}
    for tau,b in ((1.5,0.),(1.5,1.),(.5,0.)):
        s=scenario(100,tau,b);sid=s["id"];old=make(s,"EVAL",8)
        relative=f"eval/{sid}";(B/relative).mkdir(parents=True)
        write_json(B/relative/"series_manifest.json",{"R":8});store[str(B/relative)]=old
        fitdict={}
        for name in ("RE3","EXT3-C10","EXT5-C10","EXT5-C20"):
            ix=boundary.MOMENT_SETS[name];w=np.zeros(9);w[ix]=np.linalg.lstsq(J[ix].T,[0.,0.,1.],rcond=None)[0]
            fitdict[name]={"weights":w.tolist(),"status":"ok","weight_hash":content_hash([sid,name,w]),
                "moment_set":name,"covariance_method":"RAW","calibration_R":500,"batch":0,"var_cal":1.}
        path=B/f"cal/{sid}.json.gz";boundary.save_gzip(path,{"fits":fitdict})
        plan[sid]={"scenario":s,"evaluation":{"directory":relative},
            "calibration":[{"batch":0,"weights":str(path.relative_to(B)),"weights_sha256":sha256_file(path)}]}
        refs[sid]=reference(100,-3.,tau,b)
    write_json(B/"core_plan.json",plan);write_json(B/"population_references.json",refs)
    def generate(directory,s,role,R,config,version,**kw):
        calls.append((s,role,R,kw));return make(s,role,R,kw.get("batch",0),kw.get("fixed_count"),kw.get("tail"))
    original_evaluate=boundary.evaluate_frozen_contrasts
    def evaluate(*args,**kw):
        eval_calls.append({"true_b":args[3],"anchor_b":kw["anchor_b"],"N3":kw["N3"]})
        return original_evaluate(*args,**kw)
    monkeypatch.setattr(boundary,"scenario",scenario);monkeypatch.setattr(boundary,"population_diagnostic",reference)
    monkeypatch.setattr(boundary,"find_run",lambda *args:B);monkeypatch.setattr(boundary,"load_series",lambda path:store[str(path)])
    monkeypatch.setattr(boundary,"generate_series",generate);monkeypatch.setattr(boundary,"evaluate_frozen_contrasts",evaluate)
    config={"seed":12,"n":[100],"tau":1.5,"lambda3":[0,1],"fixed_b":[1],
        "direct_R":4,"critical_lambda_R":12,"critical_lambda":[0,1],"stratum_R":6,
        "smoke_prefix_R":3,"tail_R":5,"tail_tolerance":.3,"bootstrap_draws":3,
        "stratum_bootstrap_draws":2,"anchors":[0,1],"anchor_covariance":"RAW","anchor_R":500,
        "anchor_sets":["RE3","EXT3-C10","EXT5-C10","EXT5-C20"]}
    result=boundary.run_boundary(tmp_path,output,config,{"source_sha256":"frozen"})
    assert result["grid_points"]==3
    assert result["actual_reused_core_evaluation_graphs"]==16
    assert result["core_evaluation_archive_graphs"]==24
    assert result["new_unique_iid_direct_graphs"]==16 # null top-up4 plus lambda1 direct12
    assert result["new_unique_fixed_stratum_graphs"]==12 # k0 and k1, counted once
    assert result["new_unique_target_specific_tail_graphs"]==5
    assert result["new_unique_graphs"]==33 and result["direct_performance_graphs"]==32
    assert not result["conditional_strata_are_iid_performance_repetitions"]
    assert all((z["N3"] is None)==(z["true_b"]!=z["anchor_b"]) for z in eval_calls)
    fixed_calls=[c for c in calls if c[1]=="STRAT"]
    assert len(fixed_calls)==2 and all(c[3]["smoke_prefix_R"]==3 for c in fixed_calls)
    tails=[c for c in calls if c[1]=="TAIL"]
    assert len(tails)==1 and tails[0][0]["b"]==pytest.approx(.03)
    provenance=load(output/"boundary_provenance.json.gz")["100"]
    null=next(p for p in provenance if p["scenario"]["b"]==0)
    assert null["tail_source"] is None and null["stratum_weights"]["tail_status"]=="zero_weight_not_applicable"
    points=list((output/"boundary"/"100").glob("point_*.json.gz"))
    records=[load(path) for path in points]
    one=next(p for p in records if p["provenance"]["scenario"]["b"]==1)
    assert one["provenance"]["direct_R"]==8 and one["stratified_covariance"] is None
    zero=next(p for p in records if p["provenance"]["scenario"]["b"]==0)
    assert zero["mass"]["5"]["summary"]["true_retention"] is None
    assert all(v is None for v in zero["mass"]["5"]["per_graph_true_retention"])
    assert zero["stratum_uncertainty"]["fixed_library_resampling_shared_across_b"]
    low=next(p for p in records if p["provenance"]["scenario"]["b"]==.03)
    assert zero["stratum_uncertainty"]["fixed_library_indices_hash"]==low["stratum_uncertainty"]["fixed_library_indices_hash"]
    with (output/"boundary_risk.csv").open() as stream:rows=list(csv.DictReader(stream))
    assert len(rows)==24 and "clipped_mse" in rows[0]
    with (output/"boundary_background_bias.csv").open() as stream:assert len(list(csv.DictReader(stream)))==32
    assert not result["actual_COND_power_run"] and not result["weights_retrained"]
