"""Bounded, whole-graph U/D/Z enumeration for stage-3 mathematical checks.

This reference is deliberately independent of the production posterior and
pooled-moment formulas. Random effects are iid discrete values; every dyad and
triple is retained, including hidden dyads and noncandidate prior factors.
No candidate-component factorization is used after integrating random effects.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations, product
import math
from numbers import Integral
import time

import numpy as np
from scipy.special import expit, log_expit, logsumexp

from .data import Graph, all_pairs, pairs_of, probability


class ExactReferenceLimit(RuntimeError):
    """The declared finite-state reference budget is insufficient."""


def _settings(config):
    if config is not None and not isinstance(config, Mapping):
        raise TypeError("config must be a public budget mapping")
    config = dict(config or {})
    unknown = set(config) - {"max_n", "max_latent_states", "max_joint_states", "memory_cap_mb", "time_limit"}
    if unknown:
        raise ValueError(f"Unknown exact-reference public settings: {sorted(unknown)}")
    result = {"max_n": 4, "max_latent_states": 1 << 20, "max_joint_states": 1_000_000,
              "memory_cap_mb": 128.0, "time_limit": 60.0} | config
    for key in ("max_n", "max_latent_states", "max_joint_states"):
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{key} must be a positive integer")
        result[key] = int(value)
    for key in ("memory_cap_mb", "time_limit"):
        result[key] = float(result[key])
        if not math.isfinite(result[key]) or result[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    return result


def _effects(values, probs):
    values, probs = np.asarray(values, dtype=float), np.asarray(probs, dtype=float)
    if (values.ndim != 1 or not len(values) or probs.shape != values.shape or
        not np.isfinite(values).all() or not np.isfinite(probs).all() or (probs < 0).any()):
        raise ValueError("Effects and probabilities must be aligned finite vectors with nonnegative weights")
    if not math.isclose(float(probs.sum()), 1.0, rel_tol=0, abs_tol=1e-12):
        raise ValueError("Effect probabilities must sum to one")
    return values, probs / probs.sum()


def _readonly(array):
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class ExactLatentDistribution:
    n: int
    alpha: float
    pi: float
    effect_values: tuple
    effect_probs: tuple
    pairs: tuple
    triples: tuple
    dyad_states: np.ndarray
    higher_states: np.ndarray
    observations: np.ndarray
    effect_vectors: np.ndarray
    effect_probabilities: np.ndarray
    rho_by_effect: np.ndarray
    log_rho_by_effect: np.ndarray
    log1m_rho_by_effect: np.ndarray
    joint_log_weights: np.ndarray
    joint_weights: np.ndarray
    probabilities: np.ndarray
    graphs: tuple
    graph_probabilities: np.ndarray
    graph_log_probabilities: np.ndarray
    population_moments: np.ndarray
    diagnostics: dict

    @property
    def integrated_weights(self):
        return self.probabilities


def exact_latent_distribution(n, alpha, pi, effect_values, effect_probs, config=None):
    """Enumerate a finite iid-effect model; defaults permit n=3/4 only.

    ``population_moments`` follows (mu, f2, t_star, f3). ``graphs`` and its
    probability/log-probability vectors include every labelled simple graph.
    The log representation distinguishes genuine zero support from underflow.
    n=5 requires an explicit joint-state and memory budget increase.
    """
    started = time.perf_counter()
    settings = _settings(config)
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 3:
        raise ValueError("Exact U/D/Z reference requires integer n>=3")
    n, alpha, pi = int(n), float(alpha), probability(pi)
    if math.isnan(alpha):
        raise ValueError("alpha must be finite or an explicit +/-infinity endpoint")
    values, probs = _effects(effect_values, effect_probs)
    pair_count, triple_count = math.comb(n, 2), math.comb(n, 3)
    variables = pair_count + triple_count
    if n > settings["max_n"]:
        raise ExactReferenceLimit(f"Exact reference n={n} exceeds max_n={settings['max_n']}")
    latent_count, effect_count = 1 << variables, len(values) ** n
    joint_count = latent_count * effect_count
    estimated_bytes = 16 * joint_count + latent_count * (4 * variables + 12 * pair_count + 16 * n + 64)
    if (n > settings["max_n"] or latent_count > settings["max_latent_states"] or
        joint_count > settings["max_joint_states"] or estimated_bytes > settings["memory_cap_mb"] * 2 ** 20):
        raise ExactReferenceLimit(f"Exact reference budget exceeded: n={n}, latent={latent_count}, U/D/Z={joint_count}, estimated_bytes={estimated_bytes}")
    pairs, triples = all_pairs(n), tuple(combinations(range(n), 3))
    deadline = started + settings["time_limit"]
    bits = ((np.arange(latent_count, dtype=np.uint64)[:, None] >> np.arange(variables, dtype=np.uint64)) & 1).astype(np.int8)
    dyads, higher = bits[:, :len(pairs)], bits[:, len(pairs):]
    incidence = np.array([[a in pairs_of(e) for a in pairs] for e in triples], dtype=np.int8)
    observations = (dyads + higher @ incidence > 0).astype(np.int8)
    effect_ids = np.asarray(list(product(range(len(values)), repeat=n)), dtype=np.int64)
    effect_vectors = values[effect_ids]
    log_effect_probs = np.asarray([math.log(p) if p else -math.inf for p in probs])
    effect_logs = log_effect_probs[effect_ids].sum(axis=1)
    effect_weights = np.exp(effect_logs)
    eta = np.array([[alpha + u[i] + u[j] for i, j in pairs] for u in effect_vectors])
    lr, lq = log_expit(eta), log_expit(-eta)
    rhos = expit(eta)
    logpi, logq = (math.log(pi) if pi else -math.inf), (math.log1p(-pi) if pi < 1 else -math.inf)
    higher_logs = np.where(higher, logpi, logq).sum(axis=1)
    joint_logs = np.empty((effect_count, latent_count))
    for i in range(effect_count):
        if time.perf_counter() >= deadline:
            raise ExactReferenceLimit("Exact U/D/Z enumeration time limit")
        joint_logs[i] = effect_logs[i] + np.where(dyads, lr[i], lq[i]).sum(axis=1) + higher_logs
    logmass = float(logsumexp(joint_logs))
    joint_weights = np.exp(joint_logs - logmass)
    probabilities = joint_weights.sum(axis=0)
    degree_incidence = np.asarray([[i in a for i in range(n)] for a in pairs], dtype=np.int64)
    degrees = observations.astype(np.int64) @ degree_incidence
    triangle_count = sum(np.prod(observations[:, [pairs.index(a) for a in pairs_of(e)]], axis=1) for e in triples)
    statistics = np.column_stack((degrees.mean(axis=1), (degrees * (degrees - 1)).mean(axis=1),
                                   3 * triangle_count / n, (degrees * (degrees - 1) * (degrees - 2)).mean(axis=1)))
    moments = probabilities @ statistics
    graph_codes = observations.astype(np.int64) @ (1 << np.arange(len(pairs), dtype=np.int64))
    graphs = tuple(Graph(n, [a for i, a in enumerate(pairs) if code & (1 << i)]) for code in range(1 << len(pairs)))
    graph_logs = np.array([float(logsumexp(joint_logs[:, graph_codes == code])) for code in range(len(graphs))])
    graph_probs = np.exp(graph_logs)
    diagnostics = {"status": "complete", "reference_kind": "whole_graph_discrete_iid_U_D_Z",
                   "effect_assignments": effect_count, "latent_states": latent_count,
                   "joint_states": joint_count, "graph_patterns": len(graphs),
                   "normalization_error": abs(math.expm1(logmass)), "log_probability_mass": logmass,
                   "estimated_bytes": estimated_bytes, "wall_seconds": time.perf_counter() - started,
                   "information_regime": "explicit_fixed_model_mathematical_reference",
                   "component_factorization": False, "config": settings}
    arrays = (dyads, higher, observations, effect_vectors, effect_weights, rhos, lr, lq,
              joint_logs, joint_weights, probabilities, graph_probs, graph_logs, moments)
    for array in arrays:
        _readonly(array)
    return ExactLatentDistribution(n, alpha, pi, tuple(values), tuple(probs), pairs, triples,
        dyads, higher, observations, effect_vectors, effect_weights, rhos, lr, lq, joint_logs,
        joint_weights, probabilities, graphs, graph_probs, graph_logs, moments, diagnostics)


def _log_mass(distribution, mask):
    if not np.any(mask):
        return -math.inf
    return float(logsumexp(distribution.joint_log_weights[:, mask]))


def _ratio(log_numerator, log_denominator):
    if not math.isfinite(log_denominator):
        raise ValueError("Condition has zero probability")
    return 0.0 if log_numerator == -math.inf else min(1.0, max(0.0, math.exp(log_numerator - log_denominator)))


def exact_cavity_reference(graph, alpha, pi, effect_values, effect_probs, config=None, *, distribution=None):
    """Check (19), (20), and (21) against the full joint law on one graph.

    Full zero-probability observations raise. Unsupported other-hyperedge
    conditions are counted, not assigned invented posteriors. pi=1 makes (19)'s
    Ze=0 cavity condition unavailable, while direct and integrated conditionals
    remain evaluable. All returned marginal dictionaries include noncandidates.
    """
    if not isinstance(graph, Graph):
        raise TypeError("graph must be a Graph")
    started, settings = time.perf_counter(), _settings(config)
    values, probs = _effects(effect_values, effect_probs)
    pi = probability(pi)
    if distribution is None:
        distribution = exact_latent_distribution(graph.n, alpha, pi, values, probs, settings)
    d = distribution
    if (d.n != graph.n or d.alpha != float(alpha) or d.pi != pi or
        not np.array_equal(d.effect_values, values) or not np.allclose(d.effect_probs, probs, rtol=0, atol=1e-15)):
        raise ValueError("Precomputed reference belongs to different fixed parameters")
    deadline = started + settings["time_limit"]
    target = np.array([a in graph.edges for a in d.pairs], dtype=np.int8)
    full = np.all(d.observations == target, axis=1)
    evidence = _log_mass(d, full)
    if not math.isfinite(evidence):
        raise ValueError("Full observation has zero probability under the fixed model")
    direct, cavity, qs, rb_qs = {}, {}, {}, {}
    conditionals, undefined = [], 0
    cavity_errors, rb_errors, conditional_errors = [], [], []
    pair_to_id = {a: i for i, a in enumerate(d.pairs)}
    prior_log, prior0_log = (math.log(pi) if pi else -math.inf), (math.log1p(-pi) if pi < 1 else -math.inf)
    for e_id, edge in enumerate(d.triples):
        if time.perf_counter() >= deadline:
            raise ExactReferenceLimit("Cavity-reference time limit")
        ze = d.higher_states[:, e_id].astype(bool)
        direct[edge] = _ratio(_log_mass(d, full & ze), evidence)
        inside_ids = [pair_to_id[a] for a in pairs_of(edge)]
        if not all(target[inside_ids]):
            cavity[edge] = 0.0
            continue
        outside_ids = [i for i in range(len(d.pairs)) if i not in inside_ids]
        outside = np.all(d.observations[:, outside_ids] == target[outside_ids], axis=1)
        absent = outside & ~ze
        absent_logmass = _log_mass(d, absent)
        if math.isfinite(absent_logmass):
            all_inside = np.all(d.observations[:, inside_ids] == 1, axis=1)
            logq = _log_mass(d, absent & all_inside) - absent_logmass
            qs[edge] = 0.0 if logq == -math.inf else math.exp(logq)
            cavity[edge] = _ratio(prior_log, float(np.logaddexp(prior_log, prior0_log + logq)))
            cavity_errors.append(abs(cavity[edge] - direct[edge]))
            others = d.higher_states.copy()
            others[:, e_id] = 0
            covered = np.zeros_like(d.observations, dtype=bool)
            for f_id, candidate in enumerate(d.triples):
                if f_id == e_id:
                    continue
                for a in pairs_of(candidate):
                    covered[:, pair_to_id[a]] |= others[:, f_id].astype(bool)
            log_internal_prediction = np.zeros_like(d.joint_log_weights)
            for a_id in inside_ids:
                log_internal_prediction += np.where(covered[None, :, a_id], 0.0, d.log_rho_by_effect[:, None, a_id])
            log_rb_q = float(logsumexp((d.joint_log_weights + log_internal_prediction)[:, absent])) - absent_logmass
            rb_qs[edge] = 0.0 if log_rb_q == -math.inf else math.exp(log_rb_q)
            rb_errors.append(abs(rb_qs[edge] - qs[edge]))
        else:
            cavity[edge], qs[edge], rb_qs[edge] = None, None, None
        other_ids = [i for i in range(len(d.triples)) if i != e_id]
        for other_bits in product((0, 1), repeat=len(other_ids)):
            selected = tuple(d.triples[i] for i, bit in zip(other_ids, other_bits) if bit)
            same_others = np.all(d.higher_states[:, other_ids] == np.asarray(other_bits), axis=1)
            condition = full & same_others
            log_den = _log_mass(d, condition)
            if not math.isfinite(log_den):
                undefined += 1
                continue
            direct_p = _ratio(_log_mass(d, condition & ze), log_den)
            covered_pairs = {a for f in selected for a in pairs_of(f)}
            new_pairs = tuple(a for a in pairs_of(edge) if a not in covered_pairs)
            remaining = [a for a in d.pairs if a not in covered_pairs and a not in new_pairs]
            log_likelihood = np.zeros(len(d.effect_vectors))
            for a in remaining:
                a_id = pair_to_id[a]
                log_likelihood += d.log_rho_by_effect[:, a_id] if a in graph.edges else d.log1m_rho_by_effect[:, a_id]
            effect_logs = np.array([math.log(w) if w else -math.inf for w in d.effect_probabilities])
            log_remove = float(logsumexp(effect_logs + log_likelihood))
            log_uncovered = sum((d.log_rho_by_effect[:, pair_to_id[a]] for a in new_pairs), start=np.zeros(len(d.effect_vectors)))
            log_keep = float(logsumexp(effect_logs + log_likelihood + log_uncovered))
            numerator, alternative = prior_log + log_remove, prior0_log + log_keep
            integrated_p = _ratio(numerator, float(np.logaddexp(numerator, alternative)))
            error = abs(direct_p - integrated_p)
            conditional_errors.append(error)
            conditionals.append({"edge": edge, "other_selected": selected, "new_pairs": new_pairs,
                                 "direct_probability": direct_p, "integrated_probability": integrated_p,
                                 "absolute_error": error, "empty_U_prior_error": abs(integrated_p - pi) if not new_pairs else None})
    return {"status": "complete", "candidates": tuple(e for e in d.triples if set(pairs_of(e)) <= graph.edges),
            "direct_marginals": direct, "cavity_marginals": cavity, "cavity_q": qs,
            "rao_blackwell_q": rb_qs, "conditional_records": conditionals,
            "conditional_unsupported": undefined, "log_evidence": evidence,
            "evidence": math.exp(evidence), "normalization_error": d.diagnostics["normalization_error"],
            "max_cavity_error": max(cavity_errors, default=0.0), "max_rb_error": max(rb_errors, default=0.0),
            "max_conditional_error": max(conditional_errors, default=0.0),
            "cavity_supported_candidates": len(cavity_errors), "integrated_conditionals": len(conditionals),
            "information_regime": "explicit_fixed_model_mathematical_reference", "component_factorization": False,
            "wall_seconds": time.perf_counter() - started}


def validate_exact_case(n, alpha, pi, effect_values, effect_probs, config=None):
    """Aggregate every supported observed graph without running research fits."""
    started, settings = time.perf_counter(), _settings(config)
    d = exact_latent_distribution(n, alpha, pi, effect_values, effect_probs, config)
    maxima = {"max_cavity_error": 0.0, "max_rb_error": 0.0, "max_conditional_error": 0.0}
    checked, conditional_count = 0, 0
    for graph, logmass in zip(d.graphs, d.graph_log_probabilities):
        if time.perf_counter() - started >= settings["time_limit"]:
            raise ExactReferenceLimit("Complete exact-case validation time limit")
        if not math.isfinite(float(logmass)):
            continue
        result = exact_cavity_reference(graph, alpha, pi, effect_values, effect_probs, config, distribution=d)
        checked += 1
        conditional_count += result["integrated_conditionals"]
        for key in maxima:
            maxima[key] = max(maxima[key], result[key])
    return {"status": "passed" if max(maxima.values()) <= 1e-10 and d.diagnostics["normalization_error"] <= 1e-10 else "failed",
            "n": n, "alpha": alpha, "pi": pi, "population_moments": d.population_moments.tolist(),
            "positive_probability_graphs": checked, "conditional_comparisons": conditional_count,
            "normalization_error": d.diagnostics["normalization_error"], **maxima,
            "reference_diagnostics": d.diagnostics}
