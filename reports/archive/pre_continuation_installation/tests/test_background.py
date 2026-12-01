import math
import numpy as np
import pytest
from scipy.optimize._numdiff import approx_derivative

from ihr.data import Graph, all_pairs
from ihr.background import _LogisticModel, _public_prior, _update_pi, fit_logistic_background, fit_background


@pytest.mark.parametrize("model",["uniform","degree","block","degree_block"])
def test_all_pair_logistic_gradient_and_gauge_constraints(model):
    graph=Graph(5,{(0,1),(1,2),(3,4)})
    config={"partition":[0,0,0,1,1],"lambda_u":.5,"lambda_k":.7}
    engine=_LogisticModel(graph,model,config); rng=np.random.default_rng(10)
    x=rng.normal(0,.2,engine.dimension); d=rng.uniform(.05,.95,len(all_pairs(5)))
    numeric=approx_derivative(lambda z:engine.objective_gradient(z,d)[0],x).ravel()
    assert engine.objective_gradient(x,d)[1]==pytest.approx(numeric,abs=1e-7)
    rho,fitted,diag=fit_logistic_background(graph,d,model,config)
    assert len(rho)==10 and diag["all_pairs"]==10
    assert diag["success"]
    u=np.asarray(diag["u"]); groups=np.asarray(diag["partition"])
    for g in set(groups): assert u[groups==g].mean()==pytest.approx(0,abs=1e-12)
    assert "(0, 0)" not in diag["block_coefficients"]


def test_uniform_mstep_matches_fractional_complete_data_mle():
    graph=Graph(4,{(0,1)})
    expected=dict(zip(all_pairs(4),[.1,.2,.3,.4,.5,.6]))
    rho,_,_=fit_logistic_background(graph,expected,"uniform")
    assert list(rho.values())==pytest.approx([.35]*6,abs=1e-7)


def test_learned_pi_counts_full_universe_including_noncliques():
    _,shapes=_public_prior(10,3,{"prior_strength_scale":2})
    tau={(0,1,2):.7}
    pi,diag=_update_pi(10,3,tau,shapes,1e-8)
    a,b=shapes[3]
    assert pi[3]==pytest.approx((.7+a-1)/(math.comb(10,3)+a+b-2))
    assert diag["3"]["full_universe_count"]==120


def test_exact_em_evidence_monotonicity_and_matched_final_parameters():
    graph=Graph(4,{(0,1),(0,2),(1,2),(2,3)})
    fit=fit_background(graph,"degree",config={"outer_iterations":7,"initializations":["no_high","greedy"],"pi":{3:.1},"time_limit":30},rng=np.random.default_rng(123))
    for run in fit.diagnostics["runs"]:
        values=[t["log_evidence_plus_prior"] for t in run["trace"]]
        assert all(b>=a-1e-8 for a,b in zip(values,values[1:]))
    from ihr.inference import posterior
    independent=posterior(graph,fit.rho,fit.pi)
    assert independent.log_evidence==pytest.approx(fit.posterior.log_evidence)
    assert fit.pi=={3:.1}
    assert fit.diagnostics["negative_pairs_included"]
    assert fit.diagnostics["parameter_uncertainty_integrated"] is False
    assert fit.diagnostics["status"] in ("max_iterations","engineering_converged")


def test_exact_em_learned_prior_and_empty_graph_are_finite():
    graph=Graph(4,set())
    fit=fit_background(graph,"uniform",config={"outer_iterations":3,"initializations":["no_high"],"learn_pi":True,"prior_strength_scale":2,"time_limit":20})
    assert math.isfinite(fit.posterior.log_evidence)
    assert 0<fit.pi[3]<1
    assert len(fit.rho)==6
    assert fit.diagnostics["all_pair_count"]==6


def test_partition_estimated_from_graph_and_then_fixed():
    graph=Graph(6,{(0,1),(0,2),(1,2),(3,4),(3,5),(4,5)})
    fit=fit_background(graph,"degree_block",config={"outer_iterations":1,"initializations":["no_high"],"time_limit":20})
    assert fit.diagnostics["partition_kind"].startswith("estimated_partition_fixed")
    assert fit.diagnostics["partition_updated"] is False
    assert len(fit.diagnostics["partition"])==6
