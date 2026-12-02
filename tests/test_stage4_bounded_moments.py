from itertools import combinations,product
import math

import numpy as np
import pytest
from scipy.special import expit

from ihr.data import Graph,Hypergraph
from ihr.stage4_bounded_moments import (observed_absence_moment,observed_absence_moments,
    population_absence_moment,population_absence_moments,population_absence_moment_jacobian,
    population_absence_moments_discrete,_combination_ratio)


def explicit_marked_absence(graph,m):
    values=[]
    for i in range(graph.n):
        subsets=list(combinations([j for j in range(graph.n) if j!=i],m))
        values.append(sum(all(tuple(sorted((i,j))) not in graph.edges for j in B) for B in subsets)/len(subsets))
    return sum(values)/graph.n


@pytest.mark.parametrize("n",[3,4,5])
def test_observed_absence_equals_explicit_marked_set_average(n):
    edges=list(combinations(range(n),2))
    for bits in product((0,1),repeat=len(edges)):
        graph=Graph(n,{e for e,bit in zip(edges,bits) if bit})
        values=observed_absence_moments(graph,range(n))["values"]
        for m in range(n):assert values[m]==pytest.approx(explicit_marked_absence(graph,m),abs=2e-15)
        assert values[1]==pytest.approx(1-2*len(graph.edges)/(n*(n-1)))


def test_binomial_ratio_uses_integer_event_boundaries():
    for N in range(16):
        for L in range(N+1):
            for m in range(N+1):
                expected=math.comb(N-L,m)/math.comb(N,m)
                assert _combination_ratio(N,L,m)==pytest.approx(expected,abs=2e-15)
    assert _combination_ratio(1000,1,100)==pytest.approx(.9)
    assert _combination_ratio(1000,901,100)==0


def independent_latent_expectations(n,alpha,effects,weights,pi):
    pairs=list(combinations(range(n),2));triples=list(combinations(range(n),3))
    bits=np.array(list(product((0,1),repeat=len(pairs)+len(triples))))
    D,Z=bits[:,:len(pairs)],bits[:,len(pairs):]
    B=np.array([[set(a)<=set(e) for e in triples] for a in pairs],int)
    observed=(D+Z@B.T>0).astype(int)
    masses=np.zeros(len(bits))
    for indices in product(range(len(effects)),repeat=n):
        u=np.asarray(effects)[list(indices)];rho=expit([alpha+u[i]+u[j] for i,j in pairs])
        masses+=np.prod(np.asarray(weights)[list(indices)])*np.prod(np.where(D,rho,1-rho),axis=1)*np.prod(np.where(Z,pi,1-pi),axis=1)
    assert masses.sum()==pytest.approx(1.,abs=1e-12)
    codes=observed@(1<<np.arange(len(pairs)))
    graph_mass=np.bincount(codes,weights=masses,minlength=1<<len(pairs))
    statistics=[]
    for code in range(1<<len(pairs)):
        graph=Graph(n,{e for j,e in enumerate(pairs) if code&(1<<j)})
        statistics.append([explicit_marked_absence(graph,m) for m in range(n)])
    return graph_mass@np.asarray(statistics)


@pytest.mark.parametrize("n,pi",[(3,0.),(3,.12),(4,0.),(4,.12),(4,1.)])
def test_discrete_absence_population_against_full_latent_states(n,pi):
    expected=independent_latent_expectations(n,-2.1,[-.6,.9],[.7,.3],pi)
    result=population_absence_moments_discrete(n,-2.1,[-.6,.9],[.7,.3],pi*math.comb(n-1,2),range(n))
    assert result["values"]==pytest.approx(expected,abs=1e-12)
    assert result["jacobian"] is None and result["gradient_coordinates"] is None


def test_absence_analytic_jacobian_and_uniform_formula():
    n=9;x=np.array([-2.1,.7,.5]);ms=[0,1,3,8]
    result=population_absence_moments(n,*x,ms)
    for j in range(3):
        delta=np.zeros(3);delta[j]=1e-5
        numerical=(population_absence_moments(n,*(x+delta),ms,return_jacobian=False)["values"]-
                   population_absence_moments(n,*(x-delta),ms,return_jacobian=False)["values"])/2e-5
        assert result["jacobian"][:,j]==pytest.approx(numerical,abs=2e-9,rel=1e-6)
    rho=expit(x[0]);q=1-x[2]/math.comb(n-1,2)
    uniform=population_absence_moments(n,x[0],0.,x[2],ms)
    for m,value in zip(ms,uniform["values"]):
        B=math.comb(n-1,2)-math.comb(n-1-m,2)
        assert value==pytest.approx(q**B*(1-rho)**m,abs=1e-14)
    assert uniform["jacobian"][:,1]==pytest.approx(0.,abs=0.)


def test_absence_boundaries_and_one_sided_pi_one_derivative():
    assert population_absence_moments(4,-math.inf,2.,0.,[0,1,3])["values"]==pytest.approx([1.,1.,1.])
    saturated=population_absence_moments(4,math.inf,2.,1.,[0,1,3])
    assert saturated["values"]==pytest.approx([1.,0.,0.])
    assert np.isfinite(saturated["jacobian"]).all()
    n=3;alpha=-2.;value,jac=population_absence_moment_jacobian(n,alpha,0.,1.,1)
    assert value==0. and jac[2]==pytest.approx(-(1-expit(alpha)))
    step=1e-6
    assert jac[2]==pytest.approx((value-population_absence_moment(n,alpha,0.,1-step,1))/step,abs=1e-9)
    assert np.isfinite(population_absence_moments(4,-2.,1.,3.,[0,1,3])["jacobian"]).all()


def test_absence_public_domains_and_no_truth_channel():
    graph=Graph(4,{(0,1)})
    for bad in (True,1.,-1,4):
        with pytest.raises(ValueError):observed_absence_moment(graph,bad)
    with pytest.raises(TypeError):observed_absence_moment(Hypergraph(4,{(0,1)}),1)
    with pytest.raises(TypeError):observed_absence_moment(graph,1,truth="forbidden")
    with pytest.raises(ValueError):population_absence_moment(4,-2.,1.,4.,1)
    with pytest.raises(ValueError):population_absence_moment(4,-2.,-1.,1.,1)


def test_absence_underflow_metadata_distinguishes_positive_probability_from_exact_zero():
    dense=population_absence_moments(1000,0.,0.,math.comb(999,2)/2,[0,999])
    assert dense["values"][1]==0 and dense["underflow_ms"]==[999] and dense["zero_support_ms"]==[]
    assert dense["numerical_diagnostics"][1]["factor_underflow"]
    integral=population_absence_moments(4,1000.,0.,0.,[1])
    exact=population_absence_moments(4,math.inf,0.,0.,[1])
    assert integral["values"][0]==exact["values"][0]==0
    assert integral["status"]=="underflow_warning" and integral["zero_support_ms"]==[]
    assert integral["numerical_diagnostics"][0]["missing_integral_underflow"]
    assert exact["status"]=="ok" and exact["zero_support_ms"]==[1]
