from itertools import combinations,product
import math

import numpy as np
import pytest
from scipy.special import expit
from threadpoolctl import threadpool_limits

from ihr.data import Graph,Hypergraph,project
from ihr.pooled_moments import population_moments,population_moments_jacobian
from ihr.stage4_weighted_triangles import (observed_weighted_triangles,
    observed_weighted_triangle_moments,population_weighted_triangle_moment,
    population_weighted_triangle_moments,population_weighted_triangle_moments_discrete,
    evaluate_weighted_triangle_mass)


@pytest.fixture(autouse=True)
def one_thread():
    with threadpool_limits(limits=1):yield


def explicit_weights(graph,m):
    values={}
    for e in combinations(range(graph.n),3):
        if not all(a in graph.edges for a in combinations(e,2)):continue
        outside=[v for v in range(graph.n) if v not in e]
        marked=list(combinations(outside,m))
        values[e]=sum(all(tuple(sorted((u,v))) not in graph.edges for u in e for v in B) for B in marked)/len(marked)
    return values


@pytest.mark.parametrize("n",[3,4,5])
def test_observed_weights_equal_explicit_external_marked_sets(n):
    edges=list(combinations(range(n),2))
    for bits in product((0,1),repeat=len(edges)):
        graph=Graph(n,{e for e,bit in zip(edges,bits) if bit})
        batch=observed_weighted_triangle_moments(graph,range(n-2),True)
        for j,m in enumerate(range(n-2)):
            weights=explicit_weights(graph,m)
            assert batch["total"][j]==pytest.approx(3*sum(weights.values())/n,abs=1e-14)
            assert {r["edge"]:r["weights"][j] for r in batch["candidate_weights"]}==pytest.approx(weights)


def independent_weighted_latent(n,alpha,effects,weights,pi):
    pairs=list(combinations(range(n),2));triples=list(combinations(range(n),3))
    bits=np.array(list(product((0,1),repeat=len(pairs)+len(triples))))
    D,Z=bits[:,:len(pairs)],bits[:,len(pairs):]
    B=np.array([[set(a)<=set(e) for e in triples] for a in pairs],int)
    observed=(D+Z@B.T>0).astype(int)
    probability=np.zeros(len(bits))
    for indices in product(range(len(effects)),repeat=n):
        u=np.asarray(effects)[list(indices)];rho=expit([alpha+u[i]+u[j] for i,j in pairs])
        probability+=np.prod(np.asarray(weights)[list(indices)])*np.prod(np.where(D,rho,1-rho),axis=1)*np.prod(np.where(Z,pi,1-pi),axis=1)
    codes=observed@(1<<np.arange(len(pairs)))
    graph_weights=np.zeros((1<<len(pairs),len(triples),n-2))
    for code in range(1<<len(pairs)):
        graph=Graph(n,{e for j,e in enumerate(pairs) if code&(1<<j)})
        for m in range(n-2):
            ww=explicit_weights(graph,m)
            for j,e in enumerate(triples):graph_weights[code,j,m]=ww.get(e,0.)
    w=graph_weights[codes]
    total=3/n*np.einsum("s,sem->m",probability,w)
    true=3/n*np.einsum("s,se,sem->m",probability,Z,w)
    return total,true,total-true


@pytest.mark.parametrize("n,pi",[(3,0.),(3,.12),(3,1.),(4,0.),(4,.12),(4,1.)])
def test_discrete_weighted_population_true_false_against_full_latent_states(n,pi):
    expected=independent_weighted_latent(n,-2.1,[-.6,.9],[.7,.3],pi)
    result=population_weighted_triangle_moments_discrete(n,-2.1,[-.6,.9],[.7,.3],pi*math.comb(n-1,2),range(n-2))
    for key,value in zip(("total","true","false"),expected):assert result[key]==pytest.approx(value,abs=1e-12)
    assert result["jacobian"] is None


def test_weighted_analytic_gradients_batch_reuse_and_m_zero_old_identity():
    n=7;x=np.array([-2.1,.7,.5]);ms=[0,1,4,1]
    result=population_weighted_triangle_moments(n,*x,ms,16,return_jacobian=True)
    for coordinate in range(3):
        delta=np.zeros(3);delta[coordinate]=1e-5
        plus=population_weighted_triangle_moments(n,*(x+delta),ms,16)
        minus=population_weighted_triangle_moments(n,*(x-delta),ms,16)
        for key in ("total","true","false"):
            numerical=(plus[key]-minus[key])/2e-5
            assert result["jacobian"][key][:,coordinate]==pytest.approx(numerical,abs=2e-8,rel=2e-6)
    old,jac=population_moments_jacobian(n,*x,16)
    assert result["total"][0]==pytest.approx(old[2],abs=1e-12)
    assert result["jacobian"]["total"][0]==pytest.approx(jac[2],abs=1e-12)
    assert result["true"][0]==x[2]
    assert result["total"][1]==result["total"][3]
    assert np.allclose(result["total"],result["true"]+result["false"])


def test_uniform_closed_form_endpoint_polynomials_and_no_probability_floor():
    n=7;alpha=-2.;b=.8;K=math.comb(n-1,2);pi=b/K;q=1-pi;rho=expit(alpha);N=n-3
    for m in range(N+1):
        F=3*m+3*(math.comb(N,2)-math.comb(N-m,2));R=1-(1-rho)*q**(N-m)
        expected=K*q**F*(1-rho)**(3*m)*(pi+q*R**3)
        result=population_weighted_triangle_moment(n,alpha,0.,b,m,return_jacobian=True)
        assert result["total"]==pytest.approx(expected,abs=1e-13)
        assert result["jacobian"]["total"][1]==0.
    for alpha in (-math.inf,math.inf):
        value=population_weighted_triangle_moments(4,alpha,2.,0.,[0,1],return_jacobian=True)
        for key in ("total","true","false"):
            assert np.isfinite(value[key]).all() and np.isfinite(value["jacobian"][key]).all()
    value=population_weighted_triangle_moments(4,-math.inf,1.,0.,[0,1],return_jacobian=True)
    assert value["total"]==pytest.approx([0.,0.])
    assert value["jacobian"]["total"][:,2]==pytest.approx([1.,1.])
    full=population_weighted_triangle_moments(4,-2.,1.,3.,[0,1],return_jacobian=True)
    assert full["total"]==pytest.approx([3.,0.])
    assert np.isfinite(full["jacobian"]["total"]).all()
    edge=population_weighted_triangle_moment(3,-2.,0.,1.,0,return_jacobian=True)
    assert edge["jacobian"]["total"][2]==pytest.approx(1-expit(-2.)**3)


def test_gaussian_quadrature_audit_and_expected_mass_suppression():
    values=[population_weighted_triangle_moments(15,-2.,.5,.8,[0,1,3],q) for q in (16,32,64)]
    assert values[-1]["total"]==pytest.approx(values[-2]["total"],abs=1e-10)
    result=values[-1]
    ratios=result["false"]/result["true"]
    assert np.all(ratios[1:]<=ratios[0]+1e-12)
    assert np.all(result["true_retention"]<=1+1e-12)


def test_truth_mass_evaluation_is_separate_and_weights_are_not_posteriors():
    truth=Hypergraph(6,{(0,1,2),(1,3),(1,4),(3,4),(4,5)})
    graph,_=project(truth)
    score=observed_weighted_triangles(graph,1,True)
    assert score["weight_is_posterior"] is False and score["truth_used"] is False
    result=evaluate_weighted_triangle_mass(graph,truth,1)
    assert result["true"]==pytest.approx(1/6) and result["false"]==pytest.approx(0.)
    assert result["true_retention"]==pytest.approx(1/3) and result["weighted_precision"]==1.
    with pytest.raises(TypeError):observed_weighted_triangles(graph,1,truth=truth)
    with pytest.raises(TypeError):observed_weighted_triangles(truth,1)
    with pytest.raises(ValueError):observed_weighted_triangles(graph,True)
    with pytest.raises(ValueError):population_weighted_triangle_moment(4,-2.,1.,1.,2)


@pytest.mark.parametrize("alpha",[-2.1,-math.inf,math.inf])
@pytest.mark.parametrize("pi",[0.,.12,1.])
def test_fixed_non_iid_effect_local_posterior_by_complete_dyad_triple_states(alpha,pi):
    """Fixed-U identity, distinct from the integrated random-effect posterior."""
    n=4;u=np.array([-.8,.1,.7,1.2]);pairs=list(combinations(range(n),2))
    triples=list(combinations(range(n),3));e=(0,1,2);target=triples.index(e)
    bits=np.array(list(product((0,1),repeat=len(pairs)+len(triples))))
    D,Z=bits[:,:len(pairs)],bits[:,len(pairs):]
    incidence=np.array([[set(a)<=set(t) for t in triples] for a in pairs],int)
    G=(D+Z@incidence.T>0)
    eta=np.array([alpha+u[i]+u[j] for i,j in pairs])
    rho,missing=expit(eta),expit(-eta)
    mass=np.prod(np.where(D,rho,missing),axis=1)*np.prod(np.where(Z,pi,1-pi),axis=1)
    assert mass.sum()==pytest.approx(1.,abs=1e-13)
    internal=[pairs.index(a) for a in combinations(e,2)]
    clique=G[:,internal].all(axis=1);posteriors=[]
    for m in (0,1):
        marked=list(range(3,3+m))
        absent=[tuple(sorted((i,v))) for i in e for v in marked]
        columns=[pairs.index(a) for a in absent]
        external_empty=~G[:,columns].any(axis=1) if columns else np.ones(len(bits),bool)
        event=clique&external_empty
        support=float(mass[event].sum())
        direct=float(mass[event&(Z[:,target]==1)].sum()/support) if support>0 else None
        forbidden=sum(any(set(a)<=set(t) for a in absent) for t in triples)
        q_event=(1-pi)**forbidden*float(np.prod(missing[columns]))
        R=1-missing[internal]*(1-pi)**(n-3-m)
        inner_probability=pi+(1-pi)*float(np.prod(R))
        assert support==pytest.approx(q_event*inner_probability,abs=1e-13)
        # Cancelling q_event is valid only on positive event support.
        formula=pi/inner_probability if q_event>0 and inner_probability>0 else None
        if support==0:
            assert direct is None and formula is None
        else:
            assert direct==pytest.approx(formula,abs=1e-12)
        posteriors.append(direct)
    if all(value is not None for value in posteriors):
        assert posteriors[1]>=posteriors[0]-1e-12
    if pi==1 or alpha==math.inf:
        assert posteriors[1] is None  # A marked node cannot be a nonneighbor.


@pytest.mark.parametrize("n",[3,4])
def test_weighted_pi_one_gradient_matches_feasible_left_difference(n):
    b=math.comb(n-1,2);ms=list(range(n-2));h=1e-5
    at=population_weighted_triangle_moments(n,-2.,.6,b,ms,16,return_jacobian=True)
    left=population_weighted_triangle_moments(n,-2.,.6,b-h,ms,16)
    further=population_weighted_triangle_moments(n,-2.,.6,b-2*h,ms,16)
    for key in ("total","true","false"):
        derivative=(3*at[key]-4*left[key]+further[key])/(2*h)
        assert at["jacobian"][key][:,2]==pytest.approx(derivative,abs=2e-7,rel=2e-5)


def test_weighted_underflow_does_not_mislabel_ratio_as_zero_support():
    dense=population_weighted_triangle_moment(100,0.,0.,math.comb(99,2)/2,10)
    assert dense["total"]==0 and dense["status"]=="underflow_warning" and dense["zero_support_ms"]==[]
    assert dense["numerical_diagnostics"][0]["true_factor_underflow"]
    assert dense["false_true_ratio"] is None
    assert dense["numerical_diagnostics"][0]["ratio_undefined_reason"]=="numerical_underflow"
    integral=population_weighted_triangle_moment(7,1000.,0.,.5,1)
    exact=population_weighted_triangle_moment(7,math.inf,0.,.5,1)
    assert integral["total"]==exact["total"]==0
    assert integral["numerical_diagnostics"][0]["true_coefficient_underflow"]
    assert integral["numerical_diagnostics"][0]["ratio_undefined_reason"]=="numerical_underflow"
    assert exact["status"]=="ok" and exact["zero_support_ms"]==[1]
    assert exact["numerical_diagnostics"][0]["ratio_undefined_reason"]=="zero_support_event"


@pytest.mark.parametrize("b",[0.,1e-25,1e-15])
def test_sparse_background_keeps_unrounded_logmissing_and_old_c0_identity(b):
    n=7;alpha=-40.;K=math.comb(n-1,2);N=n-3;pi=b/K
    result=population_weighted_triangle_moments(n,alpha,0.,b,[0,1,N],return_jacobian=True)
    old,jac=population_moments_jacobian(n,alpha,0.,b)
    assert result["total"][0]>0
    assert result["total"][0]==pytest.approx(old[2],rel=2e-14,abs=0.)
    assert result["jacobian"]["total"][0,[0,2]]==pytest.approx(jac[2,[0,2]],rel=2e-14,abs=0.)
    assert result["jacobian"]["total"][0,1]==0.
    # Independent uniform-effect finite formula, with stable elementary probabilities.
    logmissing=-np.logaddexp(0.,alpha);rho=expit(alpha)
    for j,m in enumerate([0,1,N]):
        F=3*m*N-3*math.comb(m,2);d=N-m
        R=-math.expm1(logmissing+d*math.log1p(-pi))
        retention=math.exp(F*math.log1p(-pi)+3*m*logmissing)
        true=b*retention;false=K*math.exp((F+1)*math.log1p(-pi)+3*m*logmissing)*R**3
        assert result["false"][j]>0
        assert result["true"][j]==pytest.approx(true,rel=2e-14,abs=0.)
        assert result["false"][j]==pytest.approx(false,rel=2e-14,abs=0.)
        dfalse=K*math.exp((F+1)*math.log1p(-pi)+3*m*logmissing)*(3*R**2*rho*math.exp(logmissing+d*math.log1p(-pi))-3*m*rho*R**3)
        dtrue=-3*m*rho*true
        assert result["jacobian"]["total"][j,0]==pytest.approx(dtrue+dfalse,rel=3e-14,abs=0.)
