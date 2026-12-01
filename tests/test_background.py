import math
import numpy as np
import pytest
from scipy.optimize._numdiff import approx_derivative

from ihr.data import Graph, all_pairs
from ihr.background import _LogisticModel, _public_prior, _update_pi, fit_logistic_background, fit_background, parameter_digest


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


def test_final_inference_is_a_fresh_matched_call_with_declared_long_budget(monkeypatch):
    import ihr.background as module
    actual=module.posterior; calls=[]
    def spy(graph,rho,pi,max_order,config,rng):
        result=actual(graph,rho,pi,max_order,config,rng)
        calls.append((dict(config),parameter_digest(rho,pi),result))
        return result
    monkeypatch.setattr(module,"posterior",spy)
    graph=Graph(6,{(0,1),(1,2),(0,2),(3,4),(4,5),(3,5)})
    fit=module.fit_background(graph,"uniform",config={"outer_iterations":2,"initializations":["no_high","greedy","prior"],"time_limit":30,"inference":{"exact_limit":0,"gibbs_backend":"python"},"inner_inference":{"chains":2,"burn_in":2,"samples":10},"final_inference":{"chains":3,"burn_in":13,"samples":43}},rng=np.random.default_rng(55))
    assert calls[-1][0]["samples"]==43 and calls[-1][0]["burn_in"]==13
    assert all(call[0]["samples"]==10 for call in calls[:-1])
    assert fit.posterior is calls[-1][2] and all(fit.posterior is not call[2] for call in calls[:-1])
    assert calls[-1][1]==parameter_digest(fit.rho,fit.pi)==fit.diagnostics["rho_pi_digest"]
    final=fit.diagnostics["final_inference"]
    assert final["new_call"] and not final["reused_inner_draws"] and final["parameter_posterior_match"]
    assert final["declared_draws_completed"]
    assert fit.diagnostics["initializations_completed"]==3
    assert len(fit.diagnostics["initialization_differences"])==3
    assert fit.posterior.diagnostics["fit_parameter_digest"]==fit.diagnostics["rho_pi_digest"]


def test_probability_digest_is_order_invariant_and_sensitive_to_parameters():
    rho={(0,1):.2,(0,2):.3,(1,2):.4}
    assert parameter_digest(rho,{3:.1})==parameter_digest(dict(reversed(list(rho.items()))),{3:.1})
    assert parameter_digest(rho,{3:.1})!=parameter_digest(rho,{3:.2})
