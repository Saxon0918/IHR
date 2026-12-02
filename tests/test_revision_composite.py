"""Finite-distribution and gradient checks for revision composite objectives."""
from itertools import combinations,product
import math

import numpy as np
import pytest
from scipy.special import expit

from ihr.data import Graph,all_pairs,pairs_of
from ihr.revision_types import ParameterEstimate
import ihr.composite_likelihood as cl


def graph_states(n):
    pairs=all_pairs(n)
    return [Graph(n,{e for e,b in zip(pairs,bits) if b}) for bits in product((0,1),repeat=len(pairs))]


def full_distribution(n,rho,pi):
    pairs=all_pairs(n);triples=tuple(combinations(range(n),3));universe=pairs+triples
    result=[]
    for bits in product((0,1),repeat=len(universe)):
        probability=1.;observed=set()
        for e,b in zip(universe,bits):
            p=(rho[e] if isinstance(rho,dict) else rho) if len(e)==2 else (pi[e] if isinstance(pi,dict) else pi)
            probability*=p if b else 1-p
            if b:observed.update(pairs_of(e))
        result.append((observed,probability))
    return result


@pytest.mark.parametrize("pi",[.2,{(0,1,2):.1,(0,1,3):.2,(0,2,3):.3,(1,2,3):.4}])
def test_c1_eight_patterns_match_independent_full_h_enumeration(pi):
    rho=dict(zip(all_pairs(4),[.05,.13,.45,.25,.31,.77]));distribution=full_distribution(4,rho,pi)
    for edge in combinations(range(4),3):
        probabilities=cl.triad_pattern_probabilities(4,edge,rho,pi)
        pairs=pairs_of(edge)
        exact=[sum(p for graph,p in distribution if tuple(int(a in graph) for a in pairs)==bits) for bits in cl.PATTERNS]
        assert probabilities==pytest.approx(exact,abs=1e-12)
        assert probabilities.sum()==pytest.approx(1.,abs=1e-12)
        assert np.all(probabilities>=0)


@pytest.mark.parametrize("pi",[0.,.07,.2,.999999,1.])
@pytest.mark.parametrize("rho",[.15,dict(zip(all_pairs(4),[.05,.13,.45,.25,.31,.77])),0.,1.])
def test_c3_fast_equals_direct_all_n4_graphs_including_exact_boundaries(pi,rho):
    for graph in graph_states(4):
        direct=cl.triad_composite_loglik_direct(graph,rho,pi)
        fast=cl.triad_composite_loglik_fast(graph,rho,pi)
        assert not math.isnan(direct) and not math.isnan(fast)
        if direct==-math.inf:assert fast==-math.inf
        else:assert fast==pytest.approx(direct,abs=1e-10,rel=1e-10)


@pytest.mark.parametrize("n",[50,100])
def test_fast_identity_on_larger_development_fixtures(n):
    rng=np.random.default_rng(913+n)
    graph=Graph(n,{a for a in all_pairs(n) if rng.random()<.08})
    rho={a:float(expit(-2.5+.2*np.sin(a[0])+.2*np.cos(a[1]))) for a in all_pairs(n)}
    pi=1/math.comb(n-1,2)
    assert cl.triad_composite_loglik_fast(graph,rho,pi)==pytest.approx(cl.triad_composite_loglik_direct(graph,rho,pi),abs=1e-7,rel=1e-10)


@pytest.mark.parametrize("objective",[cl.triad_composite_value_gradient,cl.edge_composite_value_gradient])
def test_pair_logit_and_strength_gradient_for_all_n4_graphs(objective):
    eta=np.log(np.asarray([.05,.13,.45,.25,.31,.77])/(1-np.asarray([.05,.13,.45,.25,.31,.77])))
    kappa=.21;step=1e-5
    for graph in graph_states(4):
        value,grad,gk=objective(graph,eta,kappa)
        numeric=[]
        for j in range(6):
            delta=np.eye(6)[j]*step
            numeric.append((objective(graph,eta+delta,kappa)[0]-objective(graph,eta-delta,kappa)[0])/(2*step))
        nk=(objective(graph,eta,kappa+step)[0]-objective(graph,eta,kappa-step)[0])/(2*step)
        assert grad==pytest.approx(numeric,abs=1e-6,rel=1e-5)
        assert gk==pytest.approx(nk,abs=1e-6,rel=1e-5)


def test_zero_strength_right_gradient_and_n3_external_derivative():
    graph=Graph(4,{(0,1),(0,2),(1,2),(2,3)});eta=np.repeat(-1.,6)
    f,g,gk=cl.triad_composite_value_gradient(graph,eta,0.)
    h=1e-7
    numerical=(-3*f+4*cl.triad_composite_value_gradient(graph,eta,h)[0]-cl.triad_composite_value_gradient(graph,eta,2*h)[0])/(2*h)
    assert gk==pytest.approx(numerical,abs=1e-5,rel=1e-5)
    graph=Graph(3,all_pairs(3))
    f,g,gk=cl.triad_composite_value_gradient(graph,np.repeat(-2.,3),.2)
    h=1e-6
    assert gk==pytest.approx((cl.triad_composite_value_gradient(graph,np.repeat(-2.,3),.2+h)[0]-cl.triad_composite_value_gradient(graph,np.repeat(-2.,3),.2-h)[0])/(2*h),abs=1e-6)


@pytest.mark.parametrize("omega",[0.,.5,1.])
def test_centered_degree_parameter_gradient_and_declared_penalty_scale(omega):
    graph=Graph(5,{(0,1),(1,2),(0,2),(3,4)})
    config=cl._configuration({"model":"degree","lambda_u":1.7,"omega":omega})
    problem=cl._Problem(graph,config,omega);x=np.r_[-2.,[-.2,.1,.3,-.4,.2],.3]
    value,gradient=problem.value_gradient(x,True)
    numerical=[];h=1e-5
    for j in range(len(x)):
        delta=np.eye(len(x))[j]*h
        numerical.append((problem.value_gradient(x+delta,True)[0]-problem.value_gradient(x-delta,True)[0])/(2*h))
    assert gradient==pytest.approx(numerical,abs=1e-6,rel=1e-5)
    assert gradient[1:-1].sum()==pytest.approx(0.,abs=1e-12)
    pi=x[-1]/math.comb(4,2);rho=problem.engine.probabilities(x[:-1])
    expected=omega*cl.triad_composite_loglik_fast(graph,rho,pi)/3+(1-omega)*cl.edge_composite_value_gradient(graph,problem.logits(x[:-1]),x[-1])[0]-problem.penalty(x[:-1])
    assert value==pytest.approx(expected,abs=1e-12)


def test_pe06_uniform_closed_form_and_true_zero_limit():
    graph=Graph(8,{(0,1),(0,2),(1,2),(2,3),(4,5),(5,6)})
    pi=.01;m=len(graph.edges)/math.comb(8,2)
    result=cl.fit_edge_composite(graph,pi)
    assert result.method_id=="PE06-U" and result.information_regime=="oracle_pi"
    assert result.rho==pytest.approx(max(0.,1-(1-m)/(1-pi)**6))
    naive=cl.fit_naive_logistic(graph)
    corrected=cl.fit_edge_composite(graph,0.)
    assert naive.pi is None and corrected.pi==0
    assert corrected.rho==pytest.approx(naive.rho)
    near_one=cl.fit_edge_composite(graph,1-1e-12)
    assert math.isfinite(near_one.diagnostics["objective_value"]) and near_one.rho==0.
    complete=cl.fit_edge_composite(Graph(100,all_pairs(100)),1-1e-12)
    assert complete.rho==1. and complete.diagnostics["objective_value"]==0.


def test_uniform_fitting_uses_counts_not_all_pair_arrays(monkeypatch):
    graph=Graph(1000,{(i,i+1) for i in range(999)})
    monkeypatch.setattr(cl,"all_pairs",lambda n:(_ for _ in ()).throw(AssertionError("uniform must not allocate all pairs")))
    result=cl.fit_triad_composite(graph,{"model":"uniform","max_iterations":8,"time_limit":30,"max_kappa3":5,"use_moment_initial":False})
    assert isinstance(result.rho,float) and result.diagnostics["uniform_count_aggregation"]
    assert result.pi==pytest.approx(0.,abs=1e-12)
    assert result.diagnostics["all_pair_count"]==499500


def test_pe07_multistart_zero_model_and_degree_constraints():
    graph=Graph(8,{(0,1),(0,2),(1,2),(2,3),(4,5),(4,6),(5,6),(6,7)})
    config={"model":"degree","lambda_u":1.,"max_kappa3":5.,"max_iterations":40,"time_limit":30,"initial_strengths":[.1,1.,3.]}
    result=cl.fit_triad_composite(graph,config,rng=np.random.default_rng(44))
    assert isinstance(result,ParameterEstimate) and result.method_id=="PE07-D"
    assert result.information_regime=="graph_only"
    assert result.parameters["u"] and sum(result.parameters["u"])==pytest.approx(0.,abs=1e-12)
    assert len(result.rho)==28 and 0<=result.kappa3<=5.
    records=result.diagnostics["initializations"]
    assert any(r["kind"]=="independent_zero_model" and r["final_kappa3"]==0 for r in records)
    assert len({r["initial_kappa3"] for r in records if r["initial_kappa3"]>0})>=3
    assert result.diagnostics["moment_initialization"]["method_id"]=="PE05"
    assert result.diagnostics["objective_scale"].endswith("lambda_u*sum(u^2)/2")
    assert result.diagnostics["hessian_is_sampling_covariance"] is False


def test_zero_saturated_graphs_and_input_validation():
    empty=cl.fit_triad_composite(Graph(5,set()))
    assert empty.rho==0 and empty.pi==0 and empty.diagnostics["converged"]
    saturated=cl.fit_triad_composite(Graph(5,all_pairs(5)))
    assert not saturated.diagnostics["identifiable"] and saturated.rho==1.
    with pytest.raises(ValueError,match="incompatible"):cl.fit_edge_composite(Graph(5,{(0,1)}),1.)
    with pytest.raises(ValueError,match="n>=3"):cl.fit_triad_composite(Graph(2,{(0,1)}))
    with pytest.raises(ValueError,match="distinct"):cl.fit_triad_composite(Graph(5,{(0,1)}),{"initial_strengths":[1,1]})
    with pytest.raises(ValueError,match="Truth/oracle"):cl.fit_triad_composite(Graph(5,{(0,1)}),{"truth":object()})
    with pytest.raises(ValueError,match="uniform or degree"):cl.fit_triad_composite(Graph(5,{(0,1)}),{"model":"block"})


def test_graph_only_repeatability_and_oracle_initial_rejection():
    graph=Graph(6,{(0,1),(0,2),(1,2),(3,4)})
    config={"max_iterations":30,"time_limit":20,"use_moment_initial":False,"max_kappa3":4}
    first=cl.fit_triad_composite(graph,config,np.random.default_rng(45))
    second=cl.fit_triad_composite(graph,config,np.random.default_rng(45))
    assert first.rho==second.rho and first.pi==second.pi
    oracle=ParameterEstimate(6,"oracle",.1,.1,"oracle_true")
    with pytest.raises(ValueError,match="Oracle estimate"):cl.fit_triad_composite(graph,config,initial=oracle)


def test_known_pi_degree_zero_reduces_to_naive_and_stable_extreme_logits():
    graph=Graph(6,{(0,1),(0,2),(1,2),(3,4)})
    config={"model":"degree","lambda_u":1.,"max_iterations":100,"time_limit":20}
    naive=cl.fit_naive_logistic(graph,config,np.random.default_rng(1));known=cl.fit_edge_composite(graph,0.,config,np.random.default_rng(1))
    assert list(naive.rho.values())==pytest.approx(list(known.rho.values()),abs=2e-5)
    eta=np.asarray([-60.,60.,-20.,20.,-5.,5.,-10.,10.,-1.,1.,-30.,30.,-.1,.1,0.])
    value,gradient,gk=cl.triad_composite_value_gradient(graph,eta,.01)
    assert math.isfinite(value) and np.isfinite(gradient).all() and math.isfinite(gk)
