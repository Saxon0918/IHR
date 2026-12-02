from itertools import product

import numpy as np
import pytest

from ihr.stage4_s1_covariance import (audit_information_bound,
    covariance_spectrum, estimate_count_factored_covariance, score_covariance_audit)


def toy_data():
    X=np.array([[0.,1.,2.],[1.,0.,4.],[3.,2.,1.],[2.,4.,5.],[4.,3.,0.]])
    return X,np.array([0,1,0,1,1]),np.array([[1.,0.,2.],[0.,1.,-1.],[.3,.2,.5]])


def test_raw_cf_and_scaled_residual_shrinkage_against_direct_construction():
    X,N,J=toy_data();scales=np.array([2.,3.,5.]);eps=.02;lam=.2
    result=estimate_count_factored_covariance(X,N,3,.3,J,scales,shrinkages=(lam,),epsilon_relative=eps)
    direct=sum(np.outer(row-X.mean(0),row-X.mean(0)) for row in X)/4
    residual=X-N[:,None]*J[:,2]
    V=.3*.7;rs=np.cov(residual,rowvar=False)/scales[:,None]/scales[None,:]
    assert result["raw"]==pytest.approx(direct)
    assert result["cf"]==pytest.approx(np.cov(residual,rowvar=False)+V*np.outer(J[:,2],J[:,2]))
    cf=result["variants"][3]
    expected=(1-lam)*rs+lam*np.diag(np.diag(rs))+eps*np.diag(rs).mean()*np.eye(3)
    expected+=V*np.outer(J[:,2]/scales,J[:,2]/scales)
    assert cf["covariance_scaled"]==pytest.approx(expected)
    assert cf["working_covariance"] and not cf["unbiased_for_population_covariance"]


def test_null_is_actual_alias_and_zero_covariance_stays_zero():
    X=np.zeros((4,3));J=np.eye(3)
    result=estimate_count_factored_covariance(X,np.zeros(4),3,0,J)
    assert result["cf"] is result["raw"]
    assert result["residual_covariance"] is result["raw"]
    for raw,cf in zip(result["variants"][2::2],result["variants"][3::2]):
        assert cf["covariance"] is raw["covariance"]
        assert cf["epsilon_scaled"]==0
        assert cf["spectral"]["status"]=="all_zero_variance"
    assert not result["cf_is_independent_improvement_at_null"]


def test_cf_finite_sample_unbiased_over_all_ordered_iid_pairs():
    # Exact enumeration of a distribution with binomial count plus independent noise.
    b=.3;jb=np.array([2.,-1.]);states=[];prob=[]
    for N,E in product((0,1),(-1,1)):
        states.append((N,np.array([2*N+E,-N+2*E])))
        prob.append((b if N else 1-b)/2)
    mean=sum(p*x for p,(_,x) in zip(prob,states))
    population=sum(p*np.outer(x-mean,x-mean) for p,(_,x) in zip(prob,states))
    expected_raw=np.zeros((2,2));expected_cf=np.zeros((2,2));J=np.column_stack([np.zeros((2,2)),jb])
    for a,c in product(range(4),repeat=2):
        result=estimate_count_factored_covariance([states[a][1],states[c][1]],[states[a][0],states[c][0]],3,b,J,shrinkages=())
        expected_raw+=prob[a]*prob[c]*result["raw"]
        expected_cf+=prob[a]*prob[c]*result["cf"]
    assert expected_raw==pytest.approx(population)
    assert expected_cf==pytest.approx(population)


def test_information_bound_and_violation_are_retained_without_clipping():
    J=np.eye(3);Vc=.3*.7;S=np.diag([2.,3.,Vc+1.])
    good=audit_information_bound(J,S,3,.3)
    assert good["known"]["information"]<=good["complete_bound"]
    assert good["adjusted"]["information"]<=good["known"]["information"]
    assert good["psd_gap"]["psd_within_relative_roundoff"]
    bad=audit_information_bound(J,np.diag([2.,3.,Vc/2]),3,.3)
    assert bad["known_bound_audit"]["ratio"]==pytest.approx(2.)
    assert bad["known_bound_audit"]["exceeds_bound"]
    assert bad["psd_gap"]["minimum_eigenvalue"]<0
    assert not bad["information_clipped_to_bound"]


def test_rank_failure_and_scale_invariance():
    X,N,J=toy_data();S=np.cov(X,rowvar=False);a=np.array([1e-3,4.,20.])
    left=audit_information_bound(J,S,3,.3)
    right=audit_information_bound(a[:,None]*J,a[:,None]*S*a[None,:],3,.3,scales=a)
    assert right["adjusted"]["information"]==pytest.approx(left["adjusted"]["information"])
    failed=audit_information_bound(J,np.diag([1.,0.,2.]),3,.3)
    assert failed["adjusted"]["information"] is None
    assert failed["adjusted"]["status"]=="covariance_not_positive_definite"
    assert covariance_spectrum(np.array([[1.,2.],[0.,1.]]))["status"]=="not_symmetric"


def test_null_supplied_bound_and_saturated_boundary():
    null=audit_information_bound(np.eye(3),np.eye(3),3,0,null_log_bound=np.log(4.))
    assert null["bound"]==pytest.approx(4.) and null["complete_bound"] is None
    assert null["psd_gap"]["matrix_scaled"][2,2]==pytest.approx(.75)
    assert audit_information_bound(np.eye(3),np.eye(3),3,0)["bound_status"]=="null_bound_not_supplied"
    saturated=audit_information_bound(np.eye(3),np.eye(3),3,1)
    assert saturated["bound"] is None and saturated["psd_gap"] is None


def test_score_covariance_if_and_graph_bootstrap_are_linked_and_reproducible():
    X,N,J=toy_data();V=.3*.7
    a=score_covariance_audit(X,N,3,.3,J[:,2],bootstrap_draws=11,rng=np.random.default_rng(22))
    c=score_covariance_audit(X,N,3,.3,J[:,2],bootstrap_draws=11,rng=np.random.default_rng(22))
    assert a["covariance_X_count_estimate"]==pytest.approx(V*a["covariance_X_score"])
    assert a["count_covariance_mcse"]==pytest.approx(V*a["score_covariance_mcse"])
    assert a["bootstrap"]["score_covariance_replicates"]==pytest.approx(c["bootstrap"]["score_covariance_replicates"])
    assert a["bootstrap"]["count_covariance_replicates"]==pytest.approx(V*a["bootstrap"]["score_covariance_replicates"])
    assert a["two_covariance_checks_are_algebraically_linked"] and not a["is_exact_validation"]
    assert score_covariance_audit(X,np.zeros(5),3,0,J[:,2])["status"]=="boundary_not_applicable"


@pytest.mark.parametrize("bad",["count","null_count","rows","scales","shrinkage","J"])
def test_invalid_covariance_inputs(bad):
    X,N,J=toy_data();kw={"n":3,"b":.3,"scales":None,"shrinkages":(.2,)}
    if bad=="count":N=N.astype(float);N[0]=.5
    if bad=="null_count":kw["b"]=0
    if bad=="rows":X=X[:1];N=N[:1]
    if bad=="scales":kw["scales"]=[1,0,1]
    if bad=="shrinkage":kw["shrinkages"]=(.2,.2)
    if bad=="J":J=J[:2]
    with pytest.raises(ValueError):estimate_count_factored_covariance(X,N,J=J,**kw)
