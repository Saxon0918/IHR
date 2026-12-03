import numpy as np
import pytest
from scipy.optimize import least_squares
from ihr.stage4_s2r_solver import solve_s2r_fixed_weight,solve_ext3_profile_s2r
from ihr.stage4_s2_population import MOMENT_SETS,SCALES


def artificial(A=None,offset=None):
    A=np.eye(3) if A is None else np.asarray(A,float)
    def callback(n,x,name,Q=64,jacobian=True):
        ix=list(MOMENT_SETS[name]);p=len(ix);scales=SCALES[ix]
        J=np.vstack((A,np.zeros((max(0,p-3),3))))[:p]
        values=J@x
        if offset is not None:values=values+offset(Q,p)
        return {"values":values*scales,"jacobian":J*scales[:,None]}
    return callback


def test_absolute_kkt_alone_triggers_q128_polish():
    target=np.array([.4,.6,.2]);x=target*SCALES[:3]
    fit=solve_s2r_fixed_weight(100,x,"RE3",public_config={"max_nfev":1},start_grid=[],population_callback=artificial())
    audit=fit["quadrature_audit"]
    assert audit["absolute_kkt_trigger"] and not audit["quadrature_trigger"]
    assert audit["polish_attempted"]
    assert fit["kkt"]["status"]=="ok"
    assert np.allclose(fit["theta"],target,atol=1e-6)
    assert fit["joint_quality"]
    assert fit["resources"]["population_calls"]<=300
    assert np.allclose(fit["gradient_full"],-2*(x-fit["population_moments"])/SCALES[:3])


def test_original_tie_rule_keeps_unpolished_failure_visible():
    A=np.diag([100.,1.,1.]);target=np.array([1e-8,1.,.5])
    fit=solve_s2r_fixed_weight(100,(A@target)*SCALES[:3],"RE3",
        public_config={"initializations":[[0.,1.,.5]],"max_starts":1,"max_nfev":1},
        start_grid=[],population_callback=artificial(A))
    assert fit["tied_KKT_pass_exists"]
    assert fit["chosen_failed_despite_tied_pass"]
    assert fit["kkt"]["status"]!="ok" and not fit["joint_quality"]
    assert fit["theta"][0]==0
    assert any(row["Q"]==128 and row["objective"]<1e-14 for row in fit["candidates"])


def test_quadrature_alone_trigger_and_conflict_is_not_hidden():
    target=np.array([.4,.6,.2])
    callback=artificial(offset=lambda Q,p:np.full(p,0. if Q==64 else .01))
    fit=solve_s2r_fixed_weight(100,target*SCALES[:3],"RE3",start_grid=[],population_callback=callback)
    assert fit["quadrature_audit"]["quadrature_trigger"]
    assert fit["quadrature_audit"]["absolute_kkt_trigger"]
    assert fit["quadrature_audit"]["serious_integration_conflict"]
    assert not fit["joint_quality"]
    assert fit["quadrature_audit"]["final_scaled_moment_delta_inf"]>.009


def test_no_trigger_when_both_orders_and_kkt_agree():
    target=np.array([.4,.6,.2]);x=target*SCALES[:3]
    fit=solve_s2r_fixed_weight(100,x,"RE3",public_config={"initializations":[target.tolist()],"max_starts":1},
                              start_grid=[],population_callback=artificial())
    assert not fit["quadrature_audit"]["polish_triggered"]
    assert fit["joint_quality"]


def test_fixed_oracle_coordinates_mask_only_real_equalities():
    target=np.array([.4,.6,.2]);x=target*SCALES[:3]
    fit=solve_s2r_fixed_weight(100,x,"RE3",fixed_coordinates={"c":.8,"v":.3},
                              start_grid=[],population_callback=artificial())
    assert fit["kkt"]["status"]=="ok"
    assert np.array_equal(fit["theta"][:2],[.8,.3])
    assert np.allclose(fit["gradient_full"][:2],[.8,-.6])
    assert fit["fixed_coordinates"]=={0:.8,1:.3}


def test_nonfinite_population_preserves_failure_and_no_success():
    def invalid(*args,**kwargs):return {"values":np.full(3,np.nan),"jacobian":np.eye(3)}
    fit=solve_s2r_fixed_weight(100,np.zeros(3),"RE3",start_grid=[],population_callback=invalid)
    assert fit["status"]=="no_legal_candidate" and fit["failures"]
    assert not fit["legal_output"]
    assert fit["resources"]["population_calls"]>0


def test_ftol_success_is_not_canonical_kkt():
    def fun(x):return np.r_[100*(x*x-.2),1e8]
    def jac(x):return np.vstack((np.diag(200*x),np.zeros((1,3))))
    fit=least_squares(fun,[.1,.3,.8],jac=jac,ftol=1e-4,xtol=1e-4,gtol=1e-13)
    gradient=2*jac(fit.x).T@fun(fit.x)
    # Huge irreducible residual causes a true documented ftol success while
    # canonical gradient is still far outside the fixed S2r threshold.
    assert fit.success and np.max(np.abs(gradient))>1e-6


def test_q128_wrapper_inherits_actual_termination():
    fit=solve_s2r_fixed_weight(100,np.array([.4,.6,.2])*SCALES[:3],"RE3",start_grid=[],population_callback=artificial())
    wrapped=[row for row in fit["candidates"] if row["source"]=="quadrature_audit"]
    assert wrapped
    for row in wrapped:
        if "optimizer_status" in row["source_lineage"]:
            assert row["optimizer_status"]==row["source_lineage"]["optimizer_status"]
    assert fit["global_certified"] is False


def test_quadrature_only_trigger_with_nonzero_orthogonal_residual():
    target=np.array([.4,.6,.2]);x=np.r_[target,0.]*SCALES[:4]
    def offset(Q,p):
        out=np.zeros(p);out[-1]=.2 if Q==64 else .3;return out
    fit=solve_s2r_fixed_weight(100,x,"RE4",start_grid=[],population_callback=artificial(offset=offset),
            public_config={"initializations":[target.tolist()],"max_starts":1})
    assert fit["quadrature_audit"]["quadrature_trigger"]
    assert not fit["quadrature_audit"]["absolute_kkt_trigger"]
    assert fit["quadrature_audit"]["polish_attempted"]


def test_independent_order_ranking_reversal_triggers_continuation():
    target=np.array([.00001,1.,.5])
    def offset(Q,p):
        out=np.zeros(p);out[0]=0. if Q==64 else -.0001;return out
    fit=solve_s2r_fixed_weight(100,target*SCALES[:3],"RE3",start_grid=[],
        population_callback=artificial(offset=offset),public_config={"max_nfev":1,"max_starts":2,
        "initializations":[[0.,1.,.5],[.0001,1.,.5]]})
    assert fit["quadrature_audit"]["ranking_trigger"]
    assert fit["quadrature_audit"]["ranking_reversals"]
    assert fit["quadrature_audit"]["polish_attempted"]


def test_unselected_failed_objective_tie_still_gets_finite_polish():
    A=np.diag([100.,1.,1.]);target=np.array([0.,1.,.5])
    fit=solve_s2r_fixed_weight(100,(A@target)*SCALES[:3],"RE3",start_grid=[],
        population_callback=artificial(A),public_config={"max_nfev":1,"max_starts":2,
        "initializations":[target.tolist(),[1e-8,1.,.5]]})
    assert fit["quadrature_audit"]["absolute_selected_kkt_trigger"] is False
    assert fit["quadrature_audit"]["tied_kkt_trigger"]
    assert fit["quadrature_audit"]["polish_attempted"]
    assert any(run["initial_theta"][0]==1e-8 for run in fit["polish_runs"])
    assert fit["kkt"]["status"]=="ok" and fit["joint_quality"]
