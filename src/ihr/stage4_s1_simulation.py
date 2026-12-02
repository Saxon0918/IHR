"""Explicit SIM-CAL latent sampling and graph-only nine-vector summaries.

The vectorized generator has the same independent Bernoulli law (and seeded
coupling) as Stage3 GEN-IID. Alpha is fixed before drawing U, never recalibrated
per graph. Fixed-count sampling is explicitly a conditional simulation API.
"""
from functools import lru_cache
import math
from numbers import Integral

import numpy as np
from scipy.special import expit

from .data import Graph,Hypergraph,all_pairs,project,_sample_order,sample_indices,combination_unrank
from .random_effects_generator import calibrate_population_intercept
from .pooled_moments import network_moments
from .stage4_bounded_moments import observed_absence_moments
from .stage4_weighted_triangles import observed_weighted_triangle_moments,evaluate_weighted_triangle_masses
from .stage4_history import rounded_marks,population_reference
from .io import content_hash

GENERATOR_VERSION="stage4_s1_vectorized_stage3_iid_same_seed_v1"
SCALES=np.array([7,70,5,1000,1,1,5,5,5.],float)


@lru_cache(maxsize=16)
def population_alpha(n,tau,a_n=5.):
    return calibrate_population_intercept(n,a_n,tau,256)


@lru_cache(maxsize=8)
def _pairs(n):
    edges=all_pairs(n);indices=np.asarray(edges,int);indices.setflags(write=False)
    return edges,indices


def observed_statistics(graph):
    if not isinstance(graph,Graph):raise TypeError("Graph-only summaries require Graph")
    am,cm=rounded_marks(graph.n,{})
    old=network_moments(graph)
    return np.r_[old["values"],observed_absence_moments(graph,am)["values"],
        observed_weighted_triangle_moments(graph,cm)["total"]]


def simulate_iid(n,alpha,tau,b,seed,*,fixed_triple_count=None):
    """SIM-CAL/EVAL only. Returns graph, complete truth, and generation metadata."""
    if isinstance(n,bool) or not isinstance(n,Integral) or n<3:raise ValueError("integer n>=3 required")
    n=int(n);alpha=float(alpha);tau=float(tau);b=float(b);K=math.comb(n-1,2);M3=math.comb(n,3)
    if not math.isfinite(alpha) or not math.isfinite(tau) or tau<0 or not math.isfinite(b) or not 0<=b<=K:
        raise ValueError("Finite alpha/tau and legal b required")
    if fixed_triple_count is not None and (isinstance(fixed_triple_count,bool) or not isinstance(fixed_triple_count,Integral) or not 0<=fixed_triple_count<=M3):
        raise ValueError("Invalid conditional triple count")
    streams=np.random.SeedSequence(int(seed)).spawn(3)
    ru,rd,rz=[np.random.default_rng(s) for s in streams]
    u=ru.normal(0,tau,n);pairs,ix=_pairs(n)
    probabilities=expit(alpha+u[ix[:,0]]+u[ix[:,1]])
    selected=rd.random(len(pairs))<probabilities
    dyads={pairs[i] for i in np.flatnonzero(selected)}
    triples=(_sample_order(n,3,b/K,rz) if fixed_triple_count is None else
        {combination_unrank(n,3,r) for r in sample_indices(M3,int(fixed_triple_count),rz)})
    truth=Hypergraph(n,dyads|triples);graph,_=project(truth)
    return graph,truth,{"generator":"GEN-IID" if fixed_triple_count is None else "GEN-IID-CONDITIONAL-N3",
        "generator_version":GENERATOR_VERSION,"n":n,"alpha":alpha,"tau":tau,"b":b,"pi":b/K,
        "u":u.tolist(),"seed":int(seed),"N3":len(triples),"dyad_count":len(dyads),
        "conditional_expected_dyad_degree":float(2*probabilities.sum()/n),
        "fixed_triple_count":fixed_triple_count,"intercept_calibrated_after_effects":False,
        "information_regime":"SIM-CAL_or_explicit_EVAL_latent_generation"}


def simulation_record(n,alpha,tau,b,seed,*,fixed_triple_count=None):
    graph,truth,meta=simulate_iid(n,alpha,tau,b,seed,fixed_triple_count=fixed_triple_count)
    _,cm=rounded_marks(n,{})
    mass=evaluate_weighted_triangle_masses(graph,truth,[0,*cm])
    return {"graph":{"n":n,"edges":sorted(graph.edges)},"truth":{"n":n,"hyperedges":sorted(truth.edges)},
        "graph_hash":content_hash({"n":n,"edges":sorted(graph.edges)}),
        "truth_hash":content_hash({"n":n,"hyperedges":sorted(truth.edges)}),
        "generation":meta,"N3":meta["N3"],"observed_moments":observed_statistics(graph),"mass":mass}


def population_diagnostic(n,alpha,tau,b):
    am,cm=rounded_marks(n,{})
    return population_reference({"generator":"GEN-IID","n":n,"tau":tau,"b":b,
        "oracle_population_alpha":alpha,"absence_ms":am,"triangle_ms":cm},
        {"quadrature_orders":[64,128],"primary_quadrature_order":128,"moment_scales":SCALES.tolist(),"quadrature_scaled_tolerance":1e-4})
