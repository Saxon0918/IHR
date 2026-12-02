"""SIM-CAL/Oracle scores and insertion identities; never graph-only inference.

Complete-data formulas use 0<b<K_n. Null inverse-background formulas require
full-support probabilities; degenerate endpoints need probability polynomials.
"""
from __future__ import annotations

from itertools import combinations
import math

import numpy as np
from scipy.special import logsumexp

from .data import Graph, Hypergraph, all_pairs, project, validate_rho
from .stage4_bounded_moments import _integer


def _model(n, b):
    n = _integer(n, "n", 3)
    if isinstance(b, (bool, np.bool_)):
        raise ValueError("b must be a finite real intensity")
    b = float(b)
    K = math.comb(n-1, 2)
    if not math.isfinite(b) or not 0 < b < K:
        raise ValueError("complete score/information require strict interior 0<b<K_n")
    return n, b, K, 1-b/K


def complete_b_information(n, b):
    n, b, _, q = _model(n, b)
    return n/(3*b*q)


def complete_b_variance(n, b):
    n, b, _, q = _model(n, b)
    return 3*b*q/n


def complete_b_score(n, b, n_triples):
    n, b, _, q = _model(n, b)
    count = _integer(n_triples, "n_triples", 0, math.comb(n, 3))
    return (count-n*b/3)/(b*q)


def _background(n, rho):
    n = _integer(n, "n", 3)
    p = validate_rho(n, rho)
    if any(not 0 < value < 1 for value in p.values()):
        raise ValueError("null score requires full support: every rho strictly between 0 and 1")
    return n, p


def _exp(logvalue):
    if logvalue == -math.inf:
        return 0.0
    return math.exp(logvalue) if logvalue <= math.log(np.finfo(float).max) else math.inf


def null_score_given_rho(graph, rho, *, return_diagnostics=False):
    """Null right score given the *true fixed* background (Oracle diagnostic).

    Sum (inverse-product-1) and the integer T-M separately to avoid needless
    loss near a saturated but strictly interior background. Signed log output
    remains available when the score overflows ordinary floating point.
    """
    if not isinstance(graph, Graph):
        raise TypeError("graph must be a Graph")
    n, p = _background(graph.n, rho)
    neighbors = [set() for _ in range(n)]
    for a, b in graph.edges:
        neighbors[a].add(b); neighbors[b].add(a)
    terms = []
    # Enumerate observed triangles, not all O(n^3) latent candidates.
    for i in range(n):
        for j in sorted(neighbors[i]):
            if j > i:
                for k in sorted(neighbors[i] & neighbors[j]):
                    if k > j:
                        terms.append(-math.log(p[(i, j)])-math.log(p[(i, k)])-math.log(p[(j, k)]))
    M, K = math.comb(n, 3), math.comb(n-1, 2)
    excess = [math.expm1(value) if value < 700 else math.inf for value in terms]
    if all(math.isfinite(value) for value in excess):
        numerator = math.fsum([len(terms)-M, *excess])
        value = numerator/K
        sign = float(np.sign(numerator))
        logabs = math.log(abs(numerator))-math.log(K) if numerator else -math.inf
    else:
        logs = terms + ([math.log(M)] if M else [])
        signs = [1.0]*len(terms) + ([-1.0] if M else [])
        lognum, sign = logsumexp(logs, b=signs, return_sign=True)
        logabs = float(lognum)-math.log(K)
        value = float(sign)*_exp(logabs)
    result = {"score": value, "sign": sign, "log_abs_score": logabs,
              "status": "overflow_warning" if not math.isfinite(value) else "ok",
              "information_regime": "oracle_fixed_background_null_right_score",
              "marginal_graph_only_score": False}
    return result if return_diagnostics else value


def conditional_null_score_variance(n, rho, *, return_diagnostics=False):
    """Exact null score variance conditional on fixed full-support rho."""
    n, p = _background(n, rho)
    logs = []
    for e in combinations(range(n), 3):
        inverse_log = -math.fsum(math.log(p[a]) for a in combinations(e, 2))
        # log(expm1(x)), preserving x near zero and avoiding exp(x) overflow.
        logs.append(math.log(math.expm1(inverse_log)) if inverse_log < 700 else inverse_log + math.log1p(-math.exp(-inverse_log)))
    factor = (n-2)*(n-3)
    if factor:
        logs += [math.log(factor)+math.log1p(-value)-math.log(value) for value in p.values()]
    logvalue = float(logsumexp(logs))-2*math.log(math.comb(n-1, 2))
    value = _exp(logvalue)
    result = {"variance": value, "log_variance": logvalue,
              "status": "overflow_warning" if not math.isfinite(value) else "underflow_warning" if value == 0 else "ok",
              "ordered_shared_edge_pair_factor": factor,
              "information_regime": "oracle_fixed_background_null_right_score"}
    return result if return_diagnostics else value


def null_score_upper_log(n, alpha, tau):
    """log E_U Var(S_0,U | U), an upper bound for graph-only null information."""
    n = _integer(n, "n", 3)
    alpha, tau = float(alpha), float(tau)
    if not math.isfinite(alpha) or not math.isfinite(tau) or tau < 0:
        raise ValueError("Gaussian inverse-background bound requires finite alpha and finite tau>=0")
    v, M, K = tau*tau, math.comb(n, 3), math.comb(n-1, 2)
    # Merge the two A*exp(v) terms: 3*M + C(n,2)*(n-2)*(n-3)=3*M*(n-2).
    logs = [math.log(3*M*(n-2))-alpha+v,
            math.log(3*M)-2*alpha+3*v, math.log(M)-3*alpha+6*v]
    return float(logsumexp(logs))-2*math.log(K)


def forced_insertion_pair(dyads, triples, edge):
    """Remove only selected latent Z_e, then force it on, preserving all D/Z_-e."""
    if not isinstance(dyads, Graph) or not isinstance(triples, Hypergraph) or dyads.n != triples.n:
        raise TypeError("dyads Graph and latent triples Hypergraph must have the same n")
    if any(len(e) != 3 for e in triples.edges):
        raise ValueError("latent triples must contain size-3 hyperedges only")
    selected = Hypergraph(dyads.n, [edge]).edges
    chosen = next(iter(selected))
    if len(chosen) != 3:
        raise ValueError("forced candidate must have size 3")
    without = Hypergraph(dyads.n, set(dyads.edges) | (triples.edges-{chosen}))
    before = project(without)[0]
    after = Graph(dyads.n, before.edges | set(combinations(chosen, 2)))
    return before, after


def forced_insertion_difference(dyads, triples, edge, statistic):
    """Per-uniform-candidate contribution; e must be sampled from all triples."""
    before, after = forced_insertion_pair(dyads, triples, edge)
    old_value, new_value = np.asarray(statistic(before), float), np.asarray(statistic(after), float)
    if old_value.shape != new_value.shape:
        raise ValueError("paired statistic outputs must have the same shape")
    difference = new_value-old_value
    if not np.isfinite(difference).all():
        raise ValueError("statistic differences must be finite")
    return {"difference": difference, "derivative_contribution": dyads.n/3*difference,
            "information_regime": "sim_cal_latent_forced_insertion",
            "candidate_must_be_uniform_over_all_triples": True}
