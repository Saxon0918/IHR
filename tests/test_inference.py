"""Independent finite-state verification of inference, rather than mirrored code."""
from itertools import combinations, product
import math

import numpy as np
import pytest
from scipy.special import logsumexp

from ihr.data import Graph, Hypergraph, all_pairs, pairs_of, project
from ihr.inference import posterior, score, full_log_score, local_delta, milp_map, chain_diagnostics, InferenceTimeout, noise_candidate_universe, clear_inference_cache


def brute(n,rho,pi,s=1.,f=0.,max_order=3):
    pairs=all_pairs(n); higher=tuple(e for k in range(3,max_order+1) for e in combinations(range(n),k)); universe=pairs+higher
    records=[]
    for bits in product((0,1),repeat=len(universe)):
        h={e for e,b in zip(universe,bits) if b}
        probability=1.
        for e,b in zip(universe,bits):
            p=rho[e] if len(e)==2 else pi[e]
            probability*=p if b else 1-p
        covered={a for e in h for a in pairs_of(e)}
        records.append((np.asarray(bits),probability,covered))
    for observed in product((0,1),repeat=len(pairs)):
        weights=[]
        for bits,p,covered in records:
            for a,x in zip(pairs,observed):
                q=s if a in covered else f
                p*=q if x else 1-q
            weights.append(p)
        mass=sum(weights)
        if mass:
            inclusion=np.asarray(weights) @ np.asarray([r[0] for r in records])/mass
            yield Graph(n,{a for a,b in zip(pairs,observed) if b}), mass, dict(zip(universe,inclusion)), max(weights)/mass


@pytest.mark.parametrize("heterogeneous",[False,True])
def test_e0_05_all_graphs_full_joint_marginalization(heterogeneous):
    pairs=all_pairs(4); triples=tuple(combinations(range(4),3))
    rho=dict(zip(pairs,[.05,.13,.45,.25,.31,.77] if heterogeneous else [.15]*6))
    pi=dict(zip(triples,[.1,.2,.3,.4] if heterogeneous else [.2]*4))
    evidence_total=0.
    for graph,mass,inc,_ in brute(4,rho,pi):
        p=posterior(graph,rho,pi)
        assert math.exp(p.log_evidence)==pytest.approx(mass,abs=1e-12)
        evidence_total+=math.exp(p.log_evidence)
        for e,value in inc.items():
            assert (p.dyad_prob if len(e)==2 else p.higher_prob).get(e,0.)==pytest.approx(value,abs=1e-12)
        joint_log=full_log_score(graph,{e for e in p.joint_map_edges if len(e)==3},rho,pi)
        covered={a for e in p.joint_map_edges if len(e)==3 for a in pairs_of(e)}
        joint_log+=sum(math.log(max(rho[a],1-rho[a])) for a in covered)
        # Actual joint mode, independently enumerated by brute().
        assert math.exp(joint_log)/mass==pytest.approx(_,abs=1e-12)
    assert evidence_total==pytest.approx(1.,abs=1e-12)


def test_e0_06_local_deltas_and_conditionals():
    graph=Graph(4,all_pairs(4)); edges=tuple(combinations(range(4),3)); rho=.23; pi=.17
    for bits in product((0,1),repeat=4):
        selected={e for e,b in zip(edges,bits) if b}
        for e in edges:
            if e in selected:
                delta=local_delta(graph,selected,e,rho,pi,"remove")
                assert delta==pytest.approx(score(graph,selected-{e},rho,pi)-score(graph,selected,rho,pi))
            else:
                delta=local_delta(graph,selected,e,rho,pi)
                actual=full_log_score(graph,selected|{e},rho,pi)-full_log_score(graph,selected,rho,pi)
                assert delta==pytest.approx(actual,abs=1e-12)
                conditional=math.exp(actual)/(1+math.exp(actual))
                covered={a for f in selected for a in pairs_of(f)}
                odds=(pi/(1-pi))*rho**(-sum(a not in covered for a in pairs_of(e)))
                assert conditional==pytest.approx(odds/(1+odds))


def test_e0_07_pair_components_sharing_only_one_node():
    edges=((0,1,2),(0,3,4)); graph=Graph(5,{a for e in edges for a in pairs_of(e)})
    p=posterior(graph,.2,.1)
    assert len(p.diagnostics["components"])==2
    logs=[]
    for bits in product((0,1),repeat=2):
        logs.append(full_log_score(graph,{e for e,b in zip(edges,bits) if b},.2,.1))
    assert p.log_evidence==pytest.approx(logsumexp(logs))
    assert list(p.higher_prob.values())==pytest.approx([(.1/.9)/(.2**3+.1/.9)]*2)
    selected={e for e in p.feasible_edges if len(e)>=3}
    assert full_log_score(graph,selected,.2,.1)==pytest.approx(max(logs),abs=1e-12)
    joint_logs=[]
    for bits in product((0,1),repeat=2):
        state={e for e,b in zip(edges,bits) if b}
        covered={a for e in state for a in pairs_of(e)}
        joint_logs.append(full_log_score(graph,state,.2,.1)+len(covered)*math.log(.8))
    selected={e for e in p.joint_map_edges if len(e)>=3}
    covered={a for e in selected for a in pairs_of(e)}
    assert full_log_score(graph,selected,.2,.1)+len(covered)*math.log(.8)==pytest.approx(max(joint_logs),abs=1e-12)


@pytest.mark.parametrize("joint",[False,True])
def test_e0_10_milp_matches_exact_map(joint):
    graph=Graph(4,all_pairs(4)); rho=dict(zip(all_pairs(4),[.05,.13,.45,.25,.31,.77])); pi=.2
    p=posterior(graph,rho,pi); solved=milp_map(graph,rho,pi,joint=joint)
    assert solved["status"]=="optimal"
    chosen={e for e in (p.joint_map_edges if joint else p.feasible_edges) if len(e)==3}
    target=full_log_score(graph,chosen,rho,pi)
    if joint:
        covered={a for e in chosen for a in pairs_of(e)}
        target+=sum(math.log(max(rho[a],1-rho[a])) for a in covered)
    assert solved["full_log_score"]==pytest.approx(target,abs=1e-10)


def test_map_targets_differ_and_marginal_decisions_can_violate_projection():
    graph=Graph(3,all_pairs(3)); p=posterior(graph,.8,.45)
    assert (0,1,2) in p.feasible_edges
    assert (0,1,2) not in p.joint_map_edges
    graph=Graph(4,{(0,1),(0,2),(1,2),(0,3),(1,3)})
    p=posterior(graph,.1,.002)
    assert all(v<.5 for v in p.higher_prob.values())
    assert project(Hypergraph(4,p.marginal_edges))[0]!=graph
    assert project(Hypergraph(4,p.feasible_edges))[0]==graph


def test_e0_11_gibbs_marginals_and_state_distribution():
    graph=Graph(4,all_pairs(4)); exact=posterior(graph,.2,.1)
    sampled=posterior(graph,.2,.1,config={"exact_limit":0,"chains":4,"burn_in":500,"samples":2000,"time_limit":60},rng=np.random.default_rng(1234))
    assert max(abs(exact.higher_prob[e]-sampled.higher_prob[e]) for e in exact.higher_prob)<.035
    assert max(abs(exact.cover_prob[e]-sampled.cover_prob[e]) for e in exact.cover_prob)<.035
    component=sampled.diagnostics["components"][0]
    edges=tuple(exact.higher_prob); logs=[]
    for mask in range(16): logs.append(full_log_score(graph,{e for i,e in enumerate(edges) if mask&(1<<i)},.2,.1))
    probabilities=np.exp(np.asarray(logs)-logsumexp(logs))
    empirical=component["small_component_state_probabilities"]
    tv=.5*sum(abs(float(p)-empirical.get(str(mask),0.)) for mask,p in enumerate(probabilities))
    assert tv<.05
    diag=component["sampling_diagnostics"]
    assert diag["rhat"] is not None and diag["ess"]>0
    assert diag["mixing_guaranteed"] is False


def test_e0_13_noisy_marginalization_and_nonclique_candidates():
    rho=dict(zip(all_pairs(3),[.13,.4,.7])); pi={(0,1,2):.2}
    for graph,mass,inc,_ in brute(3,rho,pi,.85,.08):
        p=posterior(graph,rho,pi,config={"noise":{"sensitivity":.85,"false_positive":.08}})
        assert p.log_evidence==pytest.approx(math.log(mass),abs=1e-12)
        for e,value in inc.items(): assert {**p.dyad_prob,**p.higher_prob}[e]==pytest.approx(value,abs=1e-12)
        assert p.higher_prob[(0,1,2)]>0
    large=posterior(Graph(10,set()),.1,.1,config={"noise":{"s":.9,"f":.1}})
    assert large.log_evidence is None and large.diagnostics["candidate_space_restricted"]
    with pytest.raises(NotImplementedError): posterior(Graph(10,set()),.1,.1,max_order=4,config={"noise":{"s":.9,"f":.1}})


def test_e0_13_n4_noisy_full_joint_and_l4_nested_inference():
    rho=dict(zip(all_pairs(4),[.05,.13,.45,.25,.31,.77]))
    pi=dict(zip(combinations(range(4),3),[.1,.2,.3,.4]))
    for graph,mass,inc,_ in brute(4,rho,pi,.83,.07):
        p=posterior(graph,rho,pi,config={"noise":{"s":.83,"f":.07}})
        assert math.exp(p.log_evidence)==pytest.approx(mass,abs=1e-12)
        assert list(p.dyad_prob.values())==pytest.approx([inc[a] for a in all_pairs(4)],abs=1e-12)
        assert list(p.higher_prob.values())==pytest.approx([inc[e] for e in combinations(range(4),3)],abs=1e-12)
    pi[(0,1,2,3)]=.2
    for graph,mass,inc,_ in brute(4,rho,pi,max_order=4):
        p=posterior(graph,rho,pi,max_order=4)
        assert math.exp(p.log_evidence)==pytest.approx(mass,abs=1e-12)
        for e,value in inc.items(): assert {**p.dyad_prob,**p.higher_prob}.get(e,0.)==pytest.approx(value,abs=1e-12)


def test_degenerate_parameters_impossible_evidence_and_boundaries():
    empty=Graph(4,set()); p=posterior(empty,0.,0.)
    assert p.log_evidence==0 and not p.marginal_edges
    complete=Graph(4,all_pairs(4)); p=posterior(complete,1.,1.)
    assert p.log_evidence==0 and all(v==1 for v in p.higher_prob.values()) and all(v==1 for v in p.dyad_prob.values())
    p=posterior(Graph(3,all_pairs(3)),0.,1.)
    assert p.higher_prob[(0,1,2)]==1 and not any(p.dyad_prob.values())
    with pytest.raises(ValueError,match="zero probability"): posterior(Graph(3,{(0,1)}),0.,0.)
    with pytest.raises(ValueError,match="missing for pair"): posterior(complete,{(0,1):.1},.1)
    with pytest.raises(InferenceTimeout): posterior(complete,.1,.1,config={"time_limit":0})


def test_constant_chain_diagnostics_are_explicitly_undefined():
    diag=chain_diagnostics([np.ones((20,2)) for _ in range(4)])
    assert diag["rhat"] is None and diag["ess"] is None
    assert all(e["status"]=="constant" for e in diag["quantities"])


def test_truncation_evidence_is_not_mislabeled_complete_evidence():
    graph=Graph(4,all_pairs(4))
    full=posterior(graph,.2,.1)
    truncated=posterior(graph,.2,.1,config={"max_candidates":1})
    assert truncated.diagnostics["status"]=="truncated"
    assert truncated.log_evidence is None
    assert truncated.diagnostics["posterior_exact_for_complete_model"] is False
    mass=truncated.diagnostics["restricted_log_joint_mass_G_and_omitted_zero"]
    assert mass<full.log_evidence
    assert truncated.diagnostics["posterior_condition"]=="omitted feasible candidates fixed to zero"


def test_extreme_background_impossible_cliques_and_exact_boundary_support():
    complete=Graph(4,all_pairs(4))
    p=posterior(complete,0.,.2)
    assert math.isfinite(p.log_evidence)
    assert all(v==pytest.approx(1.) for v in p.cover_prob.values())
    assert not any(p.dyad_prob.values())
    with pytest.raises(ValueError,match="zero probability"):
        posterior(Graph(4,{(0,1),(0,2),(1,2)}),.2,1.)
    with pytest.raises(ValueError,match="require exact inference"):
        posterior(complete,0.,.2,config={"exact_limit":0})
    p=posterior(complete,1e-100,1e-50)
    assert math.isfinite(p.log_evidence)
    assert all(math.isfinite(v) and 0<=v<=1 for v in p.higher_prob.values())


def test_python_numba_use_identical_pregenerated_streams_without_shortening_budget():
    pytest.importorskip("numba")
    graph=Graph(6,all_pairs(6))
    config={"exact_limit":0,"chains":3,"burn_in":41,"samples":83,"thin":2,"time_limit":60}
    python=posterior(graph,.2,.03,config={**config,"gibbs_backend":"python"},rng=np.random.default_rng(999))
    accelerated=posterior(graph,.2,.03,config={**config,"gibbs_backend":"numba"},rng=np.random.default_rng(999))
    assert python.higher_prob==accelerated.higher_prob
    assert python.cover_prob==accelerated.cover_prob
    assert python.feasible_edges==accelerated.feasible_edges
    for p in (python,accelerated):
        d=p.diagnostics["components"][0]
        assert d["chain_draws"]==[83]*3 and d["completed_sweeps"]==3*(41+83*2)
        assert d["declared_draws_completed"] and p.diagnostics["declared_draws_completed"]
        assert len(set(d["chain_seeds"]))==3 and d["ess_per_second"] is not None
    assert python.diagnostics["gibbs_backends"]==["python"]
    assert accelerated.diagnostics["gibbs_backends"]==["numba"]


def test_numba_auto_fallback_is_explicit(monkeypatch):
    import ihr.inference as module
    monkeypatch.setattr(module,"_NUMBA_KERNEL",None)
    monkeypatch.setattr(module,"_NUMBA_ERROR","fixture unavailable")
    config={"exact_limit":0,"chains":2,"burn_in":10,"samples":20,"gibbs_backend":"auto"}
    result=posterior(Graph(3,all_pairs(3)),.2,.1,config=config,rng=np.random.default_rng(2))
    assert result.diagnostics["gibbs_backends"]==["python"]
    assert "fixture unavailable" in result.diagnostics["components"][0]["backend_fallback_reason"]


def test_graph_cache_never_caches_rho_pi_terms_or_normalizers():
    clear_inference_cache(); graph=Graph(4,all_pairs(4))
    first=posterior(graph,.1,.1)
    second=posterior(graph,.4,.2)
    assert not first.diagnostics["candidate_cache_hit"] and second.diagnostics["candidate_cache_hit"]
    assert first.higher_prob!=second.higher_prob and first.log_evidence!=second.log_evidence
    assert second.log_evidence==pytest.approx(logsumexp([full_log_score(graph,{e for i,e in enumerate(combinations(range(4),3)) if mask&(1<<i)},.4,.2) for mask in range(16)]))
    for name in ("candidate_enumeration_seconds","terms_setup_seconds","inference_seconds","decisions_seconds"):
        assert second.diagnostics[name]>=0


def test_wedge_candidates_are_common_graph_only_restricted_support():
    graph=Graph(10,{(0,1),(1,2),(2,3),(3,4),(2,4)})
    config={"noise":{"s":.85,"f":.04},"noise_candidate_policy":"wedge"}
    universe=noise_candidate_universe(graph,3,config)
    expected={e for e in combinations(range(10),3) if sum(a in graph.edges for a in pairs_of(e))>=2}
    assert set(universe["candidates"])==expected
    result=posterior(graph,.1,.02,config=config)
    assert set(result.candidate_universe)==expected
    assert result.log_evidence is None and result.diagnostics["candidate_space_restricted"]
    assert result.diagnostics["candidate_recall"] is None
    assert result.diagnostics["posterior_exact_for_complete_model"] is False
    assert result.diagnostics["coverage_objective_submodularity_claimed"] is False
    assert (0,1,2) in result.higher_prob and (0,1,3) not in result.higher_prob
    assert result.diagnostics["restricted_log_joint_mass_G_and_omitted_zero"]==pytest.approx(logsumexp([full_log_score(graph,{e for i,e in enumerate(universe["candidates"]) if mask&(1<<i)},.1,.02,config=config) for mask in range(1<<len(expected))]))


def test_large_sensitivity_one_uses_exact_feasible_support_and_empty_map_is_checked():
    graph=Graph(10,{(0,1),(1,2),(0,2),(2,3)})
    config={"noise":{"s":1.,"f":.03},"noise_candidate_policy":"wedge"}
    result=posterior(graph,.1,.01,config=config)
    assert set(result.higher_prob)=={(0,1,2)}
    assert result.log_evidence is not None and not result.diagnostics["candidate_space_restricted"]
    graph=Graph(7,all_pairs(7))
    result=posterior(graph,.8,.001,config={"exact_limit":0,"chains":2,"burn_in":0,"samples":8,"gibbs_backend":"python"},rng=np.random.default_rng(1))
    assert not any(len(e)>2 for e in result.feasible_edges)
    assert not any(len(e)>2 for e in result.joint_map_edges)
    assert result.diagnostics["components"][0]["map_empty_state_evaluated"]


@pytest.mark.parametrize("noisy",[False,True])
def test_accelerated_sampler_matches_exact_for_l4_and_signed_noisy_weights(noisy):
    graph=Graph(4,{(0,1),(1,2),(0,2),(2,3)}) if noisy else Graph(5,all_pairs(5))
    config={"noise":{"s":.8,"f":.04}} if noisy else {}
    order=3 if noisy else 4
    pi={3:.08,4:.025}
    exact=posterior(graph,.2,pi,max_order=order,config=config)
    sampled=posterior(graph,.2,pi,max_order=order,config={**config,"exact_limit":0,"chains":4,"burn_in":500,"samples":1500,"gibbs_backend":"auto"},rng=np.random.default_rng(442))
    assert max(abs(exact.higher_prob[e]-sampled.higher_prob[e]) for e in exact.higher_prob)<.035
    assert max(abs(exact.cover_prob[a]-sampled.cover_prob[a]) for a in exact.cover_prob)<.035
    assert sampled.diagnostics["declared_draws_completed"]
