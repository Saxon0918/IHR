"""Fixed-parameter posterior perturbation diagnostics (protocol E1--E4).

Log perturbation bounds deliberately reject changes of support.  The separate
small-graph reference enumerator does support boundary probabilities.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations, product
import math

import numpy as np
from scipy.special import expit, logsumexp

from .data import Graph, all_pairs, pairs_of, probability, specified_orders, validate_rho, validate_pi


def _prob(spec, edge):
    if isinstance(spec, Mapping):
        if edge not in spec and len(edge) not in spec:
            raise ValueError(f"Missing probability for {edge}")
        return probability(spec.get(edge, spec.get(len(edge))))
    return probability(spec)


def _candidates(candidates):
    result = tuple(tuple(edge) for edge in candidates)
    for edge in result:
        if len(edge) < 3 or tuple(sorted(set(edge))) != edge:
            raise ValueError("Candidates must be distinct canonical hyperedges of order >=3")
        if any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) or i < 0 for i in edge):
            raise ValueError("Candidate node identifiers must be nonnegative integers")
    if len(set(result)) != len(result):
        raise ValueError("Duplicate candidates")
    return result


def _interior_logit(value):
    if not 0 < value < 1:
        raise ValueError("Logit perturbation requires interior priors; compute support changes separately")
    return math.log(value) - math.log1p(-value)


def _positive_log(value):
    if value == 0:
        raise ValueError("Log perturbation requires positive backgrounds; compute support changes separately")
    return math.log(value)


def conditional_log_odds(edge, other_selected, rho, pi):
    """Conditional inclusion log odds with all other higher states fixed.

    Interior pi and positive rho are required. ``other_selected`` must omit e;
    overlap changes the set of newly covered pairs, not their multiplicity.
    """
    edge = _candidates((edge,))[0]
    selected = _candidates(other_selected)
    if edge in selected:
        raise ValueError("other_selected must exclude the candidate being conditioned on")
    covered = {pair for candidate in selected for pair in pairs_of(candidate)}
    return _interior_logit(_prob(pi, edge)) - sum(
        _positive_log(_prob(rho, pair)) for pair in pairs_of(edge) if pair not in covered
    )


def conditional_perturbation(edge, other_selected, rho, estimated_rho, pi,
                             estimated_pi=None, threshold=0.5):
    """Exact E1 log-odds change, its absolute bound, and a decision certificate."""
    edge = _candidates((edge,))[0]
    selected = _candidates(other_selected)
    estimated_pi = pi if estimated_pi is None else estimated_pi
    threshold = probability(threshold, "threshold")
    if not 0 < threshold < 1:
        raise ValueError("threshold must be strictly between zero and one")
    baseline = conditional_log_odds(edge, selected, rho, pi)
    changed = conditional_log_odds(edge, selected, estimated_rho, estimated_pi)
    covered = {pair for candidate in selected for pair in pairs_of(candidate)}
    new_pairs = tuple(pair for pair in pairs_of(edge) if pair not in covered)
    errors = [_positive_log(_prob(estimated_rho, a)) - _positive_log(_prob(rho, a)) for a in new_pairs]
    prior_delta = _interior_logit(_prob(estimated_pi, edge)) - _interior_logit(_prob(pi, edge))
    absolute_bound = sum(map(abs, errors)) + abs(prior_delta)
    margin = abs(baseline - _interior_logit(threshold))
    return {
        "baseline_log_odds": baseline, "estimated_log_odds": changed,
        "log_odds_change": prior_delta - sum(errors), "prior_logit_change": prior_delta,
        "new_pairs": new_pairs, "absolute_log_odds_bound": absolute_bound,
        "probability_difference": abs(float(expit(changed)) - float(expit(baseline))),
        "probability_difference_bound": min(1.0, absolute_bound / 4),
        "decision_certified_unchanged": absolute_bound < margin,
        "threshold": threshold,
    }


def posterior_max_probability(edge, rho, pi):
    """E4 attainable marginal upper bound, including legitimate null priors."""
    edge = _candidates((edge,))[0]
    prior = _prob(pi, edge)
    if prior == 0:
        return 0.0
    if prior == 1:
        return 1.0
    background = [_prob(rho, pair) for pair in pairs_of(edge)]
    if 0 in background:
        return 1.0
    return float(expit(_interior_logit(prior) - sum(map(math.log, background))))


def _components(candidates):
    parent = list(range(len(candidates)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    for i, edge in enumerate(candidates):
        for pair in pairs_of(edge):
            if pair in first:
                parent[find(i)] = find(first[pair])
            else:
                first[pair] = i
    groups = {}
    for i in range(len(candidates)):
        groups.setdefault(find(i), []).append(i)
    return sorted((tuple(group) for group in groups.values()), key=lambda group: group[0])


def posterior_sensitivity_bound(candidates, rho, estimated_rho, pi, estimated_pi=None,
                                exact_max_candidates=18):
    """E2/E3 oscillation bounds for the same feasible candidate universe.

    Components share *pairs*, so sharing only one node does not couple them.
    A component above ``exact_max_candidates`` uses the declared coarse bound.
    Exact component ranges add to the global exact range.  This assumes fixed
    parameters and does not integrate a shared uncertain parameter.
    """
    candidates = _candidates(candidates)
    if isinstance(exact_max_candidates, bool) or not isinstance(exact_max_candidates, int) or exact_max_candidates < 0:
        raise ValueError("exact_max_candidates must be a nonnegative integer")
    estimated_pi = pi if estimated_pi is None else estimated_pi
    involved = {a for edge in candidates for a in pairs_of(edge)}
    errors = {a: _positive_log(_prob(estimated_rho, a)) - _positive_log(_prob(rho, a)) for a in involved}
    prior_changes = [_interior_logit(_prob(estimated_pi, e)) - _interior_logit(_prob(pi, e)) for e in candidates]
    records = []
    for component in _components(candidates):
        pairs = {a for i in component for a in pairs_of(candidates[i])}
        coarse = sum(abs(errors[a]) for a in pairs) + sum(abs(prior_changes[i]) for i in component)
        oscillation = None
        if len(component) <= exact_max_candidates:
            values = []
            for bits in product((0, 1), repeat=len(component)):
                selected = [i for i, bit in zip(component, bits) if bit]
                covered = {a for i in selected for a in pairs_of(candidates[i])}
                values.append(-sum(errors[a] for a in covered) + sum(prior_changes[i] for i in selected))
            oscillation = max(values) - min(values)
        used = coarse if oscillation is None else oscillation
        records.append({"candidate_indices": component, "candidates": tuple(candidates[i] for i in component),
                        "oscillation": oscillation, "coarse_oscillation_bound": coarse,
                        "oscillation_bound": used, "tv_bound": math.tanh(used / 4),
                        "exact": oscillation is not None})
    total = sum(record["oscillation_bound"] for record in records)
    return {"oscillation": total if all(record["exact"] for record in records) else None,
            "oscillation_bound": total, "tv_bound": math.tanh(total / 4),
            "coarse_oscillation_bound": sum(record["coarse_oscillation_bound"] for record in records),
            "components": records, "fixed_parameters": True}


@dataclass
class ExactPosteriorReference:
    candidates: tuple
    joint_states: np.ndarray
    probabilities: np.ndarray
    marginal_prob: dict
    log_evidence: float


def exact_posterior_reference(graph, rho, pi, *, max_n=8, max_candidates=20):
    """Independent small-graph L=3 posterior by full higher-state enumeration.

    True dyads are analytically integrated; all absent noncandidate triple
    priors remain in the evidence. Impossible observations raise ValueError.
    """
    if not isinstance(graph, Graph):
        raise TypeError("graph must be a Graph")
    if graph.n > max_n:
        raise ValueError("Exact reference exceeds max_n")
    backgrounds = validate_rho(graph.n, rho)
    validate_pi(graph.n, pi)
    if specified_orders(pi) != (3,):
        raise ValueError("Exact reference supports only L=3")
    triples = tuple(combinations(range(graph.n), 3))
    priors = {e: _prob(pi, e) for e in triples}
    candidates = tuple(e for e in triples if set(pairs_of(e)) <= graph.edges)
    if len(candidates) > max_candidates:
        raise ValueError("Exact reference exceeds max_candidates")
    positions = {e: i for i, e in enumerate(candidates)}
    states = np.asarray(list(product((0, 1), repeat=len(candidates))), dtype=np.int8).reshape((-1, len(candidates))) if candidates else np.empty((1, 0), dtype=np.int8)
    logweights = []
    for state in states:
        covered = {a for e, bit in zip(candidates, state) if bit for a in pairs_of(e)}
        factors = [priors[e] if e in positions and state[positions[e]] else 1 - priors[e] for e in triples]
        factors.extend(backgrounds[a] if a in graph.edges else 1 - backgrounds[a]
                       for a in all_pairs(graph.n) if a not in covered)
        logweights.append(sum(math.log(p) for p in factors) if all(p > 0 for p in factors) else -math.inf)
    evidence = float(logsumexp(logweights))
    if not math.isfinite(evidence):
        raise ValueError("Observation has zero probability under supplied parameters")
    probabilities = np.exp(np.asarray(logweights) - evidence)
    marginals = probabilities @ states
    return ExactPosteriorReference(candidates, states, probabilities,
                                   dict(zip(candidates, map(float, marginals))), evidence)


def exact_posterior_sensitivity(graph, rho, estimated_rho, pi, estimated_pi=None, **reference_config):
    """Finite E2/E3 reference: actual TV and marginal changes against bounds."""
    estimated_pi = pi if estimated_pi is None else estimated_pi
    baseline = exact_posterior_reference(graph, rho, pi, **reference_config)
    changed = exact_posterior_reference(graph, estimated_rho, estimated_pi, **reference_config)
    bounds = posterior_sensitivity_bound(baseline.candidates, rho, estimated_rho, pi, estimated_pi)
    bounds.update(tv_actual=float(np.abs(baseline.probabilities - changed.probabilities).sum() / 2),
                  marginal_changes={e: abs(changed.marginal_prob[e] - baseline.marginal_prob[e]) for e in baseline.candidates},
                  baseline=baseline, estimated=changed)
    return bounds
