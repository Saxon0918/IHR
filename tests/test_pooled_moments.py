from itertools import combinations, product
import math

import numpy as np
import pytest
from scipy.special import expit

from ihr.data import Graph
from ihr.pooled_moments import (gaussian_quadrature, network_moments,
    population_moments, population_moments_discrete, population_moments_jacobian,
    fit_pooled_moments)


def enumerate_iid_moments(n, alpha, effects, weights, pi):
    pairs = list(combinations(range(n),2)); triples = list(combinations(range(n),3))
    bits = np.array(list(product([0,1],repeat=len(pairs)+len(triples))))
    D,Z = bits[:,:len(pairs)],bits[:,len(pairs):]
    B = np.array([[set(a)<=set(e) for e in triples] for a in pairs])
    G = (D+Z@B.T>0).astype(int)
    degrees = np.zeros((len(bits),n),int)
    for j,(a,b) in enumerate(pairs): degrees[:,a]+=G[:,j];degrees[:,b]+=G[:,j]
    triangles = sum(np.prod(G[:,B[:,j]],axis=1) for j in range(len(triples)))
    statistics = np.column_stack((degrees.mean(1),(degrees*(degrees-1)).mean(1),3*triangles/n,
                                  (degrees*(degrees-1)*(degrees-2)).mean(1)))
    probabilities = np.zeros(len(bits))
    for indices in product(range(len(effects)),repeat=n):
        u = np.array(effects)[list(indices)];rho=expit([alpha+u[i]+u[j] for i,j in pairs])
        probabilities += np.prod(np.array(weights)[list(indices)])*np.prod(np.where(D,rho,1-rho),axis=1)*np.prod(np.where(Z,pi,1-pi),axis=1)
    assert probabilities.sum()==pytest.approx(1.,abs=1e-12)
    return probabilities@statistics


@pytest.mark.parametrize("n,pi",[(3,0.),(3,.12),(4,0.),(4,.12),(4,1.)])
def test_exact_discrete_moments_against_complete_latent_enumeration(n,pi):
    exact=enumerate_iid_moments(n,-2.1,[-.6,.9],[.7,.3],pi)
    value=population_moments_discrete(n,-2.1,[-.6,.9],[.7,.3],pi*math.comb(n-1,2))
    assert value==pytest.approx(exact,abs=1e-12)


def test_statistics_count_closed_wedges_and_triangle_once():
    stats=network_moments(Graph(5,{(0,1),(0,2),(1,2),(2,3)}))
    assert (stats["M"],stats["W"],stats["T"])==(4,5,1)
    assert stats["values"]==pytest.approx([1.6,2.,.6,1.2])


def test_normalization_trace_and_uniform_limit():
    z,w=gaussian_quadrature(16)
    assert [w.sum(),w@z,w@(z*z)]==pytest.approx([1.,0.,1.],abs=1e-13)
    n=11;alpha=-2.;tau=.8;b=.7;K=math.comb(n-1,2);pi=b/K
    R=1-(1-expit(alpha+tau*z[:,None]+tau*z[None,:]))*(1-pi)**(n-3)
    direct=np.einsum("i,j,k,ij,ik,jk->",w,w,w,R,R,R)
    assert population_moments(n,alpha,tau,b,16)[2]==pytest.approx(b+K*(1-pi)*direct,abs=1e-12)
    rho=expit(alpha);r=1-(1-rho)*(1-pi)**(n-3)
    uniform=population_moments(n,alpha,0.,b)
    assert uniform[0]==pytest.approx((n-1)*(1-(1-rho)*(1-pi)**(n-2)))
    assert uniform[1]==pytest.approx((n-1)*(n-2)*(pi+(1-pi)*r*r))
    assert uniform[2]==pytest.approx(K*(pi+(1-pi)*r**3))


@pytest.mark.parametrize("n",[3,9])
def test_analytic_moment_jacobian(n):
    x=np.array([-2.,.7,.3]);value,jac=population_moments_jacobian(n,*x)
    for j in range(3):
        step=np.zeros(3);step[j]=1e-5
        numeric=(population_moments(n,*(x+step))-population_moments(n,*(x-step)))/2e-5
        assert jac[:,j]==pytest.approx(numeric,abs=2e-7,rel=2e-7)
    assert np.isfinite(value).all()


@pytest.mark.parametrize("n",[3,4,10])
def test_true_probability_endpoints_have_no_nan(n):
    K=math.comb(n-1,2)
    maxima=[n-1,(n-1)*(n-2),K,(n-1)*(n-2)*(n-3)]
    assert population_moments(n,-math.inf,2.,0.)==pytest.approx([0.,0.,0.,0.],abs=1e-12)
    assert population_moments(n,math.inf,2.,.3)==pytest.approx(maxima,abs=1e-10)
    assert population_moments(n,-2.,1.,K)==pytest.approx(maxima,abs=1e-10)
    assert np.isfinite(population_moments_jacobian(n,-2.,1.,K)[1]).all()


def test_fitting_exposes_boundaries_profile_and_integral_quality():
    graph=Graph(10,{(0,1),(0,2),(1,2),(3,4),(3,5),(4,5),(6,7)})
    fit=fit_pooled_moments(graph,{"max_nfev":40,"time_limit":10,"profile_b_grid":[0.,.25,1.]},np.random.default_rng(1))
    assert fit.method_id=="MOM-RE3" and fit.kappa3 is not None
    diag=fit.diagnostics
    assert diag["quadrature_order"]==64 and diag["quadrature_audit_order"]==128
    assert len(diag["scaled_jacobian_singular_values"])==3
    kinds={r["kind"] for r in diag["initializations"]}
    assert {"fixed_b_zero","fixed_tau_zero","exact_zero_background"}<=kinds
    assert len(diag["profile"])==3 and not diag["global_optimum_certified"]
    assert not hasattr(fit,"rho")
    pilot=fit_pooled_moments(graph,{"pilot_compatibility":True,"max_nfev":30,"time_limit":10})
    assert pilot.method_id=="MOM-RE3-PILOT" and len(pilot.diagnostics["initializations"])==4
    assert pilot.diagnostics["quadrature_order"]==32 and pilot.diagnostics["profile"]==[]


def test_legacy_domain_and_infeasible_asymptotic_inverse_are_explicit():
    graph=Graph(6,{(0,1),(0,2),(1,2),(4,5)})
    fit=fit_pooled_moments(graph,{"mode":"MOM-RE3-LEGACYDOMAIN","max_nfev":20,"time_limit":10,"profile_b_grid":[0.,.25]})
    assert fit.kappa3>=math.comb(5,2)*1e-8
    assert all(r["kind"]!="fixed_b_zero" for r in fit.diagnostics["initializations"])
    assert fit.diagnostics["profile"][0]["status"]=="outside_declared_domain"
    full=Graph(3,{(0,1),(0,2),(1,2)})
    asym=fit_pooled_moments(full,{"mode":"MOM-ASYM"})
    assert asym.diagnostics["status"]=="moment_infeasible" and asym.kappa3 is None
    projected=fit_pooled_moments(full,{"mode":"MOM-ASYM-PROJECTED"})
    assert projected.diagnostics["constraint_projection"] and projected.expected_dyad_degree==0
    assert fit_pooled_moments(Graph(3,set())).tau is None
    assert fit_pooled_moments(Graph(3,set()),{"mode":"MOM-ASYM"}).kappa3==0
    assert fit_pooled_moments(full).diagnostics["status"]=="not_identifiable"
    with pytest.raises(ValueError,match="Truth/oracle"):
        fit_pooled_moments(graph,{"true_b":1.})
