"""Independent controller pairing, quality and diagnostic-route checks."""
import numpy as np
import pytest

from ihr.stage4_s2r_experiments import quality, paired_summary, diagnostic_fit, METHODS
from ihr.stage4_s2_population import MOMENT_SETS, SCALES


def test_joint_quality_keeps_separate_endpoints_and_strict_overrun():
    fit={"legal_output":True,"canonical_order":128,"kkt":{"status":"ok"},"quadrature_audit":{"complete":True,
        "serious_integration_conflict":False},"resources":{"wall_seconds":29.,"time_limit":30.,
        "population_calls":299,"max_population_calls":300}}
    assert quality(fit)["joint_quality"]
    fit["resources"]["wall_seconds"]=30.00001
    assert not quality(fit)["joint_quality"]
    assert quality(fit)["wall_overage_seconds"]>0
    fit["resources"]["wall_seconds"]=29.
    fit["quadrature_audit"]["serious_integration_conflict"]=True
    assert not quality(fit)["joint_quality"]
    assert quality({"legal_output":True})["budget_quality"] is None


def make_rows():
    rows=[];old=[]
    for j in range(3):
        for method in METHODS:
            base={"graph_hash":str(j),"scenario_id":"public-fixture","n":100,"true_b":1.,
                "method":method,"legal_output":True,"b_hat":1.+.1*j,"b_error":.1*j,
                "objective":.2,"joint_quality":True,"kkt_status":"ok",
                "legal_quality":True,"kkt_quality":True,"audit_quality":True,"budget_quality":True,
                **{p+"_hat":.5 for p in ("a","c","v","tau")}}
            old.append(dict(base))
            new=dict(base);new.update(b_hat=base["b_hat"]+.001,b_error=base["b_error"]+.001,objective=.199)
            rows.append(new)
    return rows,old


def test_pairing_uses_hash_and_checks_exact_displacement_identity():
    rows,old=make_rows()
    risks,deltas,comparisons=paired_summary(rows,old,draws=20,seed=5)
    assert len(risks)==6 and len(deltas)==18 and len(comparisons)==11
    for d in deltas:
        assert abs(d["delta_b"]-.001)<1e-12
        assert abs(d["equation18_identity_error"])<1e-12
    rows[0]["b_error"]+=.4
    with pytest.raises(ValueError,match="identity"):
        paired_summary(rows,old,draws=20)


def test_missing_risk_retains_public_box_denominator():
    rows,old=make_rows()
    rows[0].update(legal_output=False,b_error=None,b_hat=None)
    risks,_,_=paired_summary(rows,old,draws=20)
    row=next(r for r in risks if r["method"]==rows[0]["method"])
    assert row["planned"]==3 and row["defined"]==2 and row["failed"]==1
    assert row["MAE_full_denominator_upper"]-row["MAE_full_denominator_lower"]==1.
    assert row["MAE"] is None
    _,_,comparisons=paired_summary(rows,old,draws=20)
    missing=next(r for r in comparisons if r["method"]==rows[0]["method"] and r["comparison"]=="new_minus_old_same_method")
    assert missing["planned"]==3 and not missing["complete_pairs"]
    assert missing["MAE_difference_full_denominator_upper"]>missing["MAE_difference_full_denominator_lower"]


def test_duplicate_pairing_rejected():
    rows,old=make_rows()
    with pytest.raises(ValueError,match="Duplicate"):
        paired_summary(rows+[rows[0]],old,draws=20)


def test_reference_and_old_point_route_execute_without_truth(monkeypatch):
    import ihr.stage4_s2r_experiments as exp
    target=np.array([.5,.75,1.1]); scale=SCALES[list(MOMENT_SETS["RE3"])]
    def callback(n,t,name,Q):
        return {"values":np.asarray(t)*scale,"jacobian":np.diag(scale)}
    monkeypatch.setattr(exp,"population_selected_moments",callback)
    monkeypatch.setattr(exp,"background_mean",lambda *a,**k:1.)
    cfg=exp.validate_public_config()
    grid=[{"theta":[0.,1.,.5],"values":np.zeros(9)}]
    # selected values have 9-element observed input by the Oracle controller.
    observed=np.zeros(9);observed[:3]=target*scale
    for route in ("REF","old_point_fixed"):
        result=diagnostic_fit(100,observed,"RE3",np.eye(3),cfg,grid,route=route,
                              start=[0.,1.,.5],time_limit=2.,call_limit=100)
        assert result["legal_output"] and result["kkt"]["status"]=="ok"
        assert not result["is_deployment_output"]
        assert result["resources"]["population_calls"]<=100
        assert result["events"]
