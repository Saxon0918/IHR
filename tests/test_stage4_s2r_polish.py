import numpy as np
import pytest
from scipy.optimize import lsq_linear
from ihr.stage4_s2r_polish import solve_box_damped_ls,polish_fixed_q128,projected_backtracking


def candidate(A,y,x):
    r=y-A@x
    return {"theta":np.asarray(x,float).copy(),"objective":float(r@r),
            "gradient_full":-2*A.T@r,"whitened_residual":r,"whitened_jacobian":A}


def test_joint_bounded_ls_is_not_clip():
    A=np.array([[1.,2.,0.],[0.,1.,0.],[0.,0.,1.]])
    y=A@np.array([2.,.5,.2]);x=np.zeros(3);lo=np.zeros(3);hi=np.ones(3)
    got=solve_box_damped_ls(y,A,x,lo,hi,radius=10.)
    ref=lsq_linear(A,y,bounds=(lo,hi),method="trf",tol=1e-14,lsq_solver="exact")
    clipped=np.clip(np.linalg.lstsq(A,y,rcond=None)[0],lo,hi)
    assert np.linalg.norm(A@clipped-y)**2>np.linalg.norm(A@got["step"]-y)**2+.1
    assert np.allclose(got["step"],ref.x,atol=1e-6)
    assert got["subproblem_kkt_inf"]<1e-10


@pytest.mark.parametrize("damping",[0.,1e-8,.1,10.])
def test_augmented_problem_independent_bvls(damping):
    rng=np.random.default_rng(144)
    A=rng.normal(size=(6,3))*np.array([.1,2.,20.]);z=rng.normal(size=6)
    x=np.array([.2,.8,.5]);lo=np.zeros(3);hi=np.ones(3);p=np.array([2.,.5,.1])
    got=solve_box_damped_ls(z,A,x,lo,hi,scale=p,radius=.3,damping=damping)
    B=np.vstack((A*p,np.sqrt(damping)*np.eye(3)));y=np.r_[z,np.zeros(3)]
    left=np.maximum((lo-x)/p,-.3);right=np.minimum((hi-x)/p,.3)
    ref=lsq_linear(B,y,bounds=(left,right),method="bvls",tol=1e-13,lsq_solver="exact")
    assert np.isclose(got["objective"],np.linalg.norm(B@ref.x-y)**2,rtol=1e-11,atol=1e-12)
    assert got["model_nonincrease"]
    assert got["pred"]>=-1e-12


def test_rank_deficient_not_uniquely_certified():
    A=np.array([[1.,1.,0.],[0.,0.,0.]])
    got=solve_box_damped_ls(np.array([1.,0.]),A,np.zeros(3),np.zeros(3),np.ones(3),radius=2.)
    assert got["rank_deficient"]
    assert np.linalg.norm(A@got["step"]-np.array([1.,0.]))<1e-10
    assert got["global_certified"] is False


def test_fixed_coordinate_not_released():
    got=solve_box_damped_ls(np.ones(3),np.eye(3),np.array([.2,0.,0.]),np.zeros(3),np.ones(3),
                             genuinely_fixed={0:.2},radius=2.)
    assert got["step"][0]==0
    assert np.allclose(got["step"][1:],1.)


@pytest.mark.parametrize("path",["R-TRF","R-HYBRID","R-GN"])
def test_polish_known_interior_and_nonzero_residual(path):
    A=np.vstack((np.diag([10.,2.,.1]),np.zeros((1,3))))
    optimum=np.array([.4,.6,.2]);y=np.r_[A[:3]@optimum,3.]
    result=polish_fixed_q128(np.array([.1,.3,.8]),lambda x,s:candidate(A,y,x),
                    np.zeros(3),np.ones(3),path=path,max_nfev=100)
    assert result["kkt"]["status"]=="ok"
    assert np.max(np.abs(result["candidate"]["theta"]-optimum)) <= 1e-6/(2*.1**2)
    assert np.isclose(result["candidate"]["objective"],9.)


def test_polish_boundary_canonical_signs():
    A=np.eye(3);y=np.array([-1.,2.,.4])
    result=polish_fixed_q128(np.array([.2,.3,.8]),lambda x,s:candidate(A,y,x),
                    np.zeros(3),np.ones(3),path="R-GN",max_nfev=100)
    assert result["kkt"]["status"]=="ok"
    assert np.allclose(result["candidate"]["theta"],[0.,1.,.4],atol=1e-8)
    assert all(not row["accepted"] or row["ared"]>=0 for row in result["trace"] if row["algorithm"]=="bounded_GN")


def test_armijo_rejects_objective_increase():
    initial=candidate(np.eye(3),np.ones(3),np.zeros(3))
    def bad(x,s):
        row=candidate(np.eye(3),np.ones(3),x);row["objective"]=initial["objective"]+1.;return row
    result,trace=projected_backtracking(np.zeros(3),initial,bad,np.zeros(3),np.ones(3))
    assert result is None and len(trace)==6
    assert not any(row["accepted"] for row in trace)


def test_timeout_retains_failure_and_initial_candidate():
    count=[0]
    def evaluate(x,s):
        count[0]+=1
        if count[0]>1:raise TimeoutError("fixture")
        return candidate(np.eye(3),np.ones(3),x)
    result=polish_fixed_q128(np.zeros(3),evaluate,np.zeros(3),np.ones(3))
    assert result["stop_reason"]=="budget_exhausted"
    assert result["candidate"] is not None and result["failures"]


def test_numerical_floor_not_success():
    def evaluate(x,s):
        return {"theta":np.asarray(x),"objective":1e30,"gradient_full":np.ones(3),
                "whitened_residual":np.array([1e15]),"whitened_jacobian":np.ones((1,3))*1e-15}
    result=polish_fixed_q128(np.full(3,.5),evaluate,np.zeros(3),np.ones(3),path="R-GN")
    assert result["kkt"]["status"]!="ok"
    assert result["stop_reason"] in ("numerical_floor","stagnation")


def test_invalid_nonfinite_and_infeasible_subproblem():
    with pytest.raises(ValueError):solve_box_damped_ls(np.ones(3),np.eye(3),np.array([-1.,0.,0.]),np.zeros(3),np.ones(3))
    with pytest.raises(ValueError):solve_box_damped_ls(np.ones(3),np.eye(3)*np.nan,np.zeros(3),np.zeros(3),np.ones(3))


def test_fixed_column_rank_cannot_hide_dependent_free_columns():
    A=np.array([[1.,0.,0.],[0.,1.,1.],[0.,0.,0.]])
    got=solve_box_damped_ls(np.ones(3),A,np.zeros(3),np.zeros(3),np.ones(3),genuinely_fixed={"c":0.},radius=1.)
    assert got["rank"]==1 and got["rank_deficient"]
    assert np.count_nonzero(got["full_singular_values"]>1e-12)==2


def test_named_fixed_coordinate_supported_by_polish_and_projection():
    A=np.eye(3);y=np.array([.3,.6,.2]);x=np.array([.8,.3,.8])
    result=polish_fixed_q128(x,lambda x,s:candidate(A,y,x),np.zeros(3),np.ones(3),
                            path="R-GN",genuinely_fixed={"c":.8})
    assert result["kkt"]["status"]=="ok" and result["candidate"]["theta"][0]==.8


@pytest.mark.parametrize("field,value",[("gradient_full",np.array([np.nan,0.,0.])),
    ("objective",float("inf")),("Q",64),("whitened_jacobian",np.ones((2,3)))])
def test_invalid_callback_records_return_explicit_failure(field,value):
    def evaluate(x,s):
        row=candidate(np.eye(3),np.ones(3),x);row[field]=value;return row
    result=polish_fixed_q128(np.zeros(3),evaluate,np.zeros(3),np.ones(3))
    assert result["stop_reason"]=="numerical_failure"
    assert result["candidate"] is None and result["kkt"] is None
    assert result["failures"]
