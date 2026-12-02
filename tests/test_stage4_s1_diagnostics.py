"""Oracle information isolation and exact algebra; no research matrix runs."""
import math

import numpy as np
import pytest

from ihr.data import Graph
from ihr.io import write_json
from ihr.pooled_moments import population_moments
from ihr.stage3_types import SharedEstimate
import ihr.stage4_s1_diagnostics as diagnostic


def test_o0_delegates_the_original_graph_only_estimator_without_reading_oracle(monkeypatch):
    graph=Graph(7,{(0,1),(1,2)});rng=np.random.default_rng(1);seen=[]
    expected=SharedEstimate(7,-2.,.5,.2,1.,"MOM-RE3")
    def existing(g,config,random):
        seen.append((g,config,random));return expected
    monkeypatch.setattr(diagnostic,"fit_pooled_moments",existing)
    result=diagnostic.fit_re3_oracle(graph,object(),{"time_limit":30},rng,mode="O0")
    assert result is expected
    assert seen[0][0] is graph and seen[0][2] is rng
    assert seen[0][1]=={"time_limit":30,"mode":"MOM-RE3","moment_scales":[7.,70.,5.]}


@pytest.mark.parametrize("mode",["O1","O2","O3"])
def test_restricted_oracle_recovers_population_target_with_same_re3_scales(monkeypatch,mode):
    graph=Graph(7,{(0,1)});truth=np.array([-2.,.4,.6]);target=population_moments(7,*truth,32)
    monkeypatch.setattr(diagnostic,"network_moments",lambda g:{"values":target})
    fit=diagnostic.fit_re3_oracle(graph,truth,{"quadrature_order":32,"quadrature_audit_order":64,"time_limit":15},mode=mode)
    assert fit.kappa3==pytest.approx(.6,abs=2e-6)
    assert fit.alpha==pytest.approx(-2.,abs=2e-6)
    assert fit.tau==pytest.approx(.4,abs=2e-6)
    assert fit.information_regime=="EVAL/ORACLE"
    assert fit.diagnostics["moment_scales"]==[7.,70.,5.]
    assert fit.diagnostics["objective"]<1e-15
    assert len([r for r in fit.diagnostics["initializations"] if r["kind"].startswith("positive_start")])==4
    assert fit.diagnostics["fixed_nuisance_makes_target_overidentified"]
    assert not fit.diagnostics["global_optimum_certified"]
    for record in fit.diagnostics["initializations"]:
        if "final_values" in record:
            for key,value in fit.diagnostics["oracle_fixed_coordinates"].items():
                assert record["final_values"][int(key)]==value


def test_oracle_true_b_is_not_an_optimization_initialization_or_fixed_target(monkeypatch):
    graph=Graph(6,{(0,1)});observed=population_moments(6,-2.,.5,.6,16)
    monkeypatch.setattr(diagnostic,"network_moments",lambda g:{"values":observed})
    cfg={"quadrature_order":16,"quadrature_audit_order":32,"time_limit":15}
    a=diagnostic.fit_re3_oracle(graph,[-2.,.5,.2],cfg,mode="O3")
    b=diagnostic.fit_re3_oracle(graph,[-2.,.5,1.2],cfg,mode="O3")
    assert a.kappa3==pytest.approx(.6,abs=1e-7)
    assert a.kappa3==b.kappa3
    assert [r["initial_values"] for r in a.diagnostics["initializations"]]==[r["initial_values"] for r in b.diagnostics["initializations"]]


def test_exact_decomposition_has_nonzero_cross_terms_and_reconstructs_squared_error(monkeypatch):
    def g(n,a,t,b,order):return np.array([a+.2*b*b,t+.1*a*b,b+.3*t*t,0.])
    def gj(n,a,t,b,order):
        return g(n,a,t,b,order),np.array([[1,0,.4*b],[.1*b,1,.1*a],[0,.6*t,1],[0,0,0]])
    monkeypatch.setattr(diagnostic,"population_moments",g)
    monkeypatch.setattr(diagnostic,"population_moments_jacobian",gj)
    truth=np.array([-2.,.5,.7]);hat=truth+[.2,.4,.3];observed=g(7,*hat,0)[:3]+[.5,-.2,.4]
    result=diagnostic.decompose_re3_error(7,observed,hat,truth)
    assert result["status"]=="ok"
    assert result["reconstructed_delta"]==pytest.approx(hat-truth,abs=1e-14)
    assert result["b_squared_error_identity_error"]<1e-14
    terms=result["b_squared_error_terms"]
    assert all(abs(terms[name])>1e-5 for name in ("linear_curvature_cross","linear_fit_cross","curvature_fit_cross"))
    assert sum(terms.values())==pytest.approx(.3**2,abs=1e-14)
    squares=sum(terms[name] for name in ("linear_squared","curvature_squared","fit_squared"))
    assert abs(squares-.3**2)>.1
    assert not result["is_regular_risk_approximation"]


def test_tau_zero_uses_variance_coordinate_and_one_sided_jacobian(monkeypatch):
    def g(n,a,t,b,order):return np.array([a+.1*b*b,t*t+.2*a*b,b+.1*t**4,0.])
    def gj(n,a,t,b,order):
        return g(n,a,t,b,order),np.array([[1,0,.2*b],[.2*b,2*t,.2*a],[0,.4*t**3,1],[0,0,0]])
    monkeypatch.setattr(diagnostic,"population_moments",g)
    monkeypatch.setattr(diagnostic,"population_moments_jacobian",gj)
    truth=[-2.,0.,.7];hat=[-1.9,.4,.9];observed=g(7,*hat,0)[:3]+[.2,.3,-.1]
    result=diagnostic.decompose_re3_error(7,observed,hat,truth)
    assert result["status"]=="ok"
    assert result["parameter_coordinates"]==["alpha","v=tau^2","b"]
    assert result["delta"][1]==pytest.approx(.16)
    assert np.array(result["jacobian"])[:,1]==pytest.approx([0,1,0],abs=1e-11)
    assert result["reconstruction_max_error"]<1e-13


def test_nonfinite_endpoint_and_singular_jacobian_are_explicit(monkeypatch):
    endpoint=diagnostic.decompose_re3_error(7,[1,2,3],[-math.inf,None,.1],[-2.,.5,.7])
    assert endpoint["status"]=="undefined_nonfinite_endpoint"
    monkeypatch.setattr(diagnostic,"population_moments_jacobian",lambda *args:(np.zeros(4),np.zeros((4,3))))
    monkeypatch.setattr(diagnostic,"population_moments",lambda *args:np.zeros(4))
    result=diagnostic.decompose_re3_error(7,[1,2,3],[-1.,.4,.9],[-2.,.5,.7])
    assert result["status"]=="undefined_singular_jacobian"
    assert "delta_linear" not in result


def test_real_re3_moment_identity_is_exact_for_a_large_parameter_error():
    truth=[-2.5,.5,.7];hat=[-1.3,1.2,1.1]
    result=diagnostic.decompose_re3_error(9,[2.8,7.3,.9],hat,truth,quadrature_order=32)
    assert result["status"]=="ok"
    assert result["reconstruction_max_error"]<2e-12
    assert result["b_squared_error_identity_error"]<2e-12


def test_s1e_gate_false_preserves_pending_without_fits(tmp_path,monkeypatch):
    import ihr.stage4_s1_experiments as experiments
    C=tmp_path/"C";write_json(C/"holdout_decision_inputs.json",{"gate_B_eligible_for_S1e":False})
    seen=[]
    def find(*args):seen.append(args[1]);return C
    monkeypatch.setattr(experiments,"find_run",find)
    monkeypatch.setattr(diagnostic,"fit_re3_oracle",lambda *a,**k:pytest.fail("Gate must prevent any fit"))
    result=diagnostic.run_error_sources(tmp_path,tmp_path/"E",{}, {"source_sha256":"frozen"})
    assert result["status"]=="pending" and result["fits_run"]==0
    assert seen==["s1c_holdout"]


@pytest.mark.parametrize("config",[{"mode":"MOM-RE4"},{"pilot_compatibility":True},{"moment_scales":[1,1,1]}])
def test_oracle_does_not_change_the_historical_moment_target_or_scaling(config):
    with pytest.raises(ValueError):diagnostic.fit_re3_oracle(Graph(7,set()),[-2.,.5,.3],config,mode="O1")


def test_metric_retains_failed_entries_in_denominator():
    result=diagnostic._metric([None,1.,-1.,math.inf])
    assert result["defined"]==2 and result["undefined"]==2
    assert result["bias"]==0 and result["mae"]==1 and result["rmse"]==1


def test_s1e_controller_uses_exact_first30_and_common_graph_for_all_four_modes(tmp_path,monkeypatch):
    import ihr.stage4_s1_experiments as experiments
    C=tmp_path/"C";B=tmp_path/"B"
    write_json(C/"holdout_decision_inputs.json",{"gate_B_eligible_for_S1e":True})
    plan={}
    for n in (100,300):
        for tau in (.5,1.5):
            for b in (0.,1.):
                sid=f"{n}{int(tau*10)}{int(b)}".zfill(16)
                s={"id":sid,"n":n,"alpha":-2.,"tau":tau,"b":b,"a_n":5.}
                plan[sid]={"scenario":s,"evaluation":{"directory":f"eval/{sid}"},
                    "calibration":[{"weights":f"cal/{sid}/weights.json.gz"}]}
    write_json(B/"core_plan.json",plan)
    monkeypatch.setattr(experiments,"find_run",lambda root,exp,h:C if exp=="s1c_holdout" else B)
    def series(path):return {"role":"EVAL","R":200,"directory":str(path),"evaluation_hash":"independent-EVAL"}
    monkeypatch.setattr(experiments,"load_series",series)
    cal={"fits":{"RE3":{"moment_set":"RE3","covariance_method":"RAW","calibration_R":500,
        "batch":0,"jacobian":np.r_[np.eye(3),np.zeros((6,3))],"calibration_covariance":np.eye(9)}}}
    def record(path):
        if path.name=="weights.json.gz":return cal
        s=plan[path.parent.parent.name]["scenario"]
        return {"graph":{"n":s["n"],"edges":[]},"role":"EVAL","replicate":int(path.name.split('.')[0]),
            "scenario":s,"graph_hash":f"{s['id']}/{path.name}"}
    monkeypatch.setattr(experiments,"read_gzip",record)
    saved=[]
    monkeypatch.setattr(experiments,"save_gzip",lambda path,value:saved.append((path,value)))
    def fitter(graph,s,config,rng,mode):
        return SharedEstimate(graph.n,s["alpha"],s["tau"],s["b"],5.,mode,
            diagnostics={"status":"ok","converged":True,"boundary":{},"wall_seconds":0.})
    monkeypatch.setattr(diagnostic,"fit_re3_oracle",fitter)
    monkeypatch.setattr(diagnostic,"diagnose_re3_error",lambda *args:{"status":"ok", "reconstruction_max_error":0.,
        "b_squared_error_terms":{key:0. for key in ("linear_squared","curvature_squared","fit_squared",
            "linear_curvature_cross","linear_fit_cross","curvature_fit_cross")}})
    out=diagnostic.run_error_sources(tmp_path,tmp_path/"E",{"seed":17},{"source_sha256":"frozen"})
    assert out["fits_run"]==960 and out["unique_evaluation_graphs_reused"]==240
    assert out["new_independent_graphs"]==0
    assert len(saved)==960
    for sid in plan:
        rows=[raw for path,raw in saved if raw["scenario"]["id"]==sid]
        assert sorted(set(r["replicate"] for r in rows))==list(range(30))
        for rep in range(30):
            group=[r for r in rows if r["replicate"]==rep]
            assert {r["mode"] for r in group}=={"O0","O1","O2","O3"}
            assert len({r["graph_hash"] for r in group})==1
            assert all(r["graph_is_reused_EVAL"] for r in group)
