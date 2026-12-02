"""Independent fixed-intercept iid/odds generators; historical CAL is unchanged."""
from __future__ import annotations

import math
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, roots_hermitenorm

from .data import Hypergraph, all_pairs, project, _sample_order
from .revision_experiments import generate_revision_instance


def _normal_pair_mean(alpha, tau, order):
    # Independent one-dimensional convolution reference, not the fitter's 2-D GH.
    z,w = roots_hermitenorm(order)
    return float(w @ expit(alpha+math.sqrt(2)*tau*z)/math.sqrt(2*math.pi))


def calibrate_population_intercept(n, expected_degree, tau, quadrature_order=256):
    if not 0 <= expected_degree <= n-1 or not math.isfinite(tau) or tau < 0:
        raise ValueError("Illegal target degree or random-effect scale")
    if expected_degree == 0: return -math.inf
    if expected_degree == n-1: return math.inf
    bound = max(100., 20*tau)
    return float(brentq(lambda alpha:(n-1)*_normal_pair_mean(alpha,tau,quadrature_order)-expected_degree,-bound,bound,xtol=1e-12))


def generate_random_effects_instance(spec, seed):
    spec = dict(spec); kind = spec.get("generator","GEN-IID")
    n = spec["n"]
    if isinstance(n,bool) or not isinstance(n,(int,np.integer)) or n<3:
        raise ValueError("Generator n must be an integer >=3")
    tau = float(spec.get("tau",spec.get("sigma_u",0.)))
    b = float(spec.get("b",spec.get("kappa3",1.)))
    if not math.isfinite(tau) or tau<0 or not math.isfinite(b) or not 0<=b<=math.comb(n-1,2):
        raise ValueError("Illegal tau or triple strength")
    if kind == "GEN-CAL":
        a = float(spec.get("a_n",spec.get("kappa2",5.)))
        graph,truth,rho,pi,meta = generate_revision_instance({"n":int(n),"kappa2":a,"kappa3":b,"sigma_u":tau},seed)
        streams = np.random.SeedSequence(seed).spawn(3)
        return graph,truth,rho,pi,{**meta,"generator":kind,"shared_tau":tau,"shared_b":b,"tau":tau,"b":b,
            "a_n_target_kind":"per_graph_conditional_mean_not_iid_population","seed":int(seed),
            "seed_streams":[{"name":name,"entropy":s.entropy,"spawn_key":list(s.spawn_key)} for name,s in zip(("u","dyads","triples"),streams)],
            "conditional_expected_dyad_degree":2*sum(rho.values())/n if isinstance(rho,dict) else (n-1)*rho}
    if kind not in {"GEN-IID","GEN-ODDS"}: raise ValueError("Unknown random-effect generator")
    order = int(spec.get("calibration_quadrature_order",256))
    if not 16<=order<=512: raise ValueError("Invalid independent calibration quadrature order")
    if kind == "GEN-IID":
        a = float(spec.get("a_n",5.))
        alpha = calibrate_population_intercept(n,a,tau,order)
        a_infty = None
    else:
        a_infty = float(spec.get("a_infty",5.))
        if not math.isfinite(a_infty) or a_infty<0: raise ValueError("Illegal odds intensity")
        alpha = math.log(a_infty/(n-1))-tau*tau if a_infty else -math.inf
        a = (n-1)*_normal_pair_mean(alpha,tau,order)
    pi = b/math.comb(n-1,2)
    if pi==1 and math.comb(n,3)>int(spec.get("max_true_triples",2_000_000)):
        raise ValueError("Saturated triple generator exceeds declared storage budget")
    streams = np.random.SeedSequence(seed).spawn(3)
    rng_u,rng_d,rng_z = [np.random.default_rng(s) for s in streams]
    u = rng_u.normal(0,tau,n)
    pairs = all_pairs(n)
    values = expit(np.array([alpha+u[i]+u[j] for i,j in pairs]))
    rho = dict(zip(pairs,map(float,values)))
    dyads = {a for a,p in zip(pairs,values) if rng_d.random()<p}
    triples = _sample_order(n,3,pi,rng_z)
    truth = Hypergraph(n,dyads|triples); graph,_ = project(truth)
    return graph,truth,rho,pi,{"generator":kind,"alpha":alpha,"u":u.tolist(),"shared_tau":tau,"shared_b":b,"tau":tau,"b":b,
        "expected_dyad_degree":a,"expected_triple_degree":b,"a_n":a,"a_infty":a_infty,
        "a_n_target_kind":"fixed_intercept_iid_population","conditional_expected_dyad_degree":float(2*values.sum()/n),
        "calibration_quadrature_order":order,"calibration_audit_error":abs((n-1)*_normal_pair_mean(alpha,tau,max(16,order//2))-a),
        "background_endpoint":"zero" if alpha==-math.inf else "one" if alpha==math.inf else None,
        "seed":int(seed),"seed_streams":[{"name":name,"entropy":s.entropy,"spawn_key":list(s.spawn_key)} for name,s in zip(("u","dyads","triples"),streams)],
        "generated_dyads":len(dyads),"generated_triads":len(triples),"node_effects_centered":False,
        "intercept_calibrated_after_effects":False}
