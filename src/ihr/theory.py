"""Finite-size identities and exhaustive checks; no empirical results invented."""
from __future__ import annotations

from itertools import combinations, product
from math import comb, exp, expm1, log, log1p, prod
from collections.abc import Mapping
import numpy as np

from .data import (_node_count, all_pairs, pairs_of, probability,
                   probability_for, specified_orders, validate_pi, validate_rho)


def _absence(p, count):
    p = probability(p)
    if count < 0:
        raise ValueError("negative candidate count")
    if count == 0 or p == 0:
        return 1.0
    if p == 1:
        return 0.0
    return exp(count * log1p(-p))


def _coverage(p, count):
    p = probability(p)
    if count == 0 or p == 0:
        return 0.0
    if p == 1:
        return 1.0
    return -expm1(count * log1p(-p))


def uniform_stats(n, p2, p3):
    n = _node_count(n)
    p2, p3 = probability(p2, "p2"), probability(p3, "p3")
    npair, ntri = comb(n, 2), comb(n, 3)
    q = _coverage(p3, max(0, n - 2))
    t = _absence(p3, max(0, n - 3))
    other_q = _coverage(p3, max(0, n - 3))
    r = p2 + (1.0 - p2) * other_q
    risk3 = ntri * sum(comb(3, m) * t**m * other_q**(3-m)
                       * min(p3, (1-p3) * p2**m) for m in range(4))
    return {
        "expected_m2": npair*p2, "expected_m3": ntri*p3,
        "pair_cover_probability": q,
        "graph_edge_probability": p2 + (1-p2)*q,
        "hidden2": npair*p2*q,
        "false3": ntri*(1-p3)*r**3,
        "oracle_risk2": npair*min(p2, 1-p2)*q,
        "oracle_risk3_coord": risk3,
        "triangles_residual_risk2_upper": npair*p2*min(
            1.0, max(0, n-2)*(p3+(1-p3)*r*r)),
        "absent_triangle_pair_probability": r,
        "assumptions": "independent_uniform_bernoulli_sizes_2_3_noiseless",
    }


def heterogeneous_stats(n, rho, pi):
    """T6/T7, conditional on fixed probabilities, for sizes 2/3 only."""
    n = _node_count(n)
    background = validate_rho(n, rho)
    validate_pi(n, pi)
    orders = specified_orders(pi)
    if any(k != 3 for k in orders):
        raise ValueError("T6/T7 mask formula is restricted to sizes 2/3")
    pairs = all_pairs(n)
    homogeneous_pi = not isinstance(pi, Mapping) or (
        set(pi).issubset({3}))
    if homogeneous_pi:
        p3 = probability_for(pi, (0, 1, 2))
        covered_probability = {a: _coverage(p3, max(0, n-2)) for a in pairs}
        def other_log_absence(pair, p):
            count = max(0, n-3)
            return float("-inf") if p3 == 1 and count else count*log1p(-p3) if count else 0.0
    else:
        log_products, ones = dict.fromkeys(pairs, 0.0), dict.fromkeys(pairs, 0)
        for edge in combinations(range(n), 3):
            p = probability_for(pi, edge)
            for a in pairs_of(edge):
                if p == 1:
                    ones[a] += 1
                else:
                    log_products[a] += log1p(-p)
        covered_probability = {
            a: 1.0 if ones[a] else -expm1(log_products[a]) for a in pairs}
        def other_log_absence(pair, p):
            remaining_ones = ones[pair] - int(p == 1)
            if remaining_ones:
                return float("-inf")
            log_value = log_products[pair] - (0.0 if p == 1 else log1p(-p))
            return min(0.0, log_value)
    false3 = risk3 = expected_m3 = 0.0
    for edge in combinations(range(n), 3):
        p = probability_for(pi, edge)
        expected_m3 += p
        edge_pairs = pairs_of(edge)
        other_logs = [other_log_absence(a, p) for a in edge_pairs]
        t = [exp(value) for value in other_logs]
        q_other = [-expm1(value) for value in other_logs]
        false3 += (1-p)*prod(background[a] + (1-background[a])*qa
                            for a, qa in zip(edge_pairs, q_other))
        for mask in product((0, 1), repeat=3):
            # mask=1 means not covered by any other triple.
            mask_probability = prod(ta if bit else qa for ta, qa, bit in zip(t, q_other, mask))
            v = prod(background[a] for a, bit in zip(edge_pairs, mask) if bit)
            risk3 += mask_probability*min(p, (1-p)*v)
    return {
        "expected_m2": sum(background.values()), "expected_m3": expected_m3,
        "hidden2": sum(background[a]*covered_probability[a] for a in pairs),
        "oracle_risk2": sum(min(background[a], 1-background[a])*covered_probability[a] for a in pairs),
        "false3": false3, "oracle_risk3_coord": risk3,
        "pair_cover_probability": covered_probability,
        "assumptions": "conditionally_independent_bernoulli_sizes_2_3_noiseless_fixed_parameters",
    }


def nested_bound(n, p_by_size, k):
    """T8 single-containing-hyperedge lower bound, not all hidden structures."""
    n = _node_count(n)
    if not isinstance(k, int) or k < 2:
        raise ValueError("k must be an integer >=2")
    if not isinstance(p_by_size, Mapping):
        raise ValueError("p_by_size must be a mapping")
    for size, p in p_by_size.items():
        if not isinstance(size, int) or size < 2:
            raise ValueError("hyperedge sizes must be integers >=2")
        probability(p)
    pk = probability(p_by_size.get(k, 0.0))
    log_absence = 0.0
    covered_certain = False
    if k <= n:
        for size, p in p_by_size.items():
            if k < size <= n:
                count = comb(n-k, size-k)
                if p == 1 and count:
                    covered_certain = True
                elif p:
                    log_absence += count*log1p(-p)
    q = 1.0 if covered_certain else -expm1(log_absence)
    total = comb(n, k) if k <= n else 0
    return {"order": k, "nested_probability": q,
            "expected_nested": total*pk*q,
            "oracle_risk_lower": total*min(pk, 1-pk)*q,
            "scope": "single_strict_superset_only"}


def phase_regions(delta2, delta3):
    delta2, delta3 = float(delta2), float(delta3)
    if not np.isfinite(delta2) or not np.isfinite(delta3) or not (-1 < delta2 < 1 and -1 < delta3 < 1):
        raise ValueError("the declared asymptotic regime requires -1<delta2,delta3<1")
    total = delta2 + delta3
    boundary = abs(total) <= 1e-12
    return {
        "delta2": delta2, "delta3": delta3,
        "exact_impossible_hidden": total > 1e-12,
        "exact_critical_hidden": boundary,
        "hidden_obstruction_vanishes": total < -1e-12,
        "exact_sufficient_triangles": max(delta2, delta3) < 0,
        "near_exact_sufficient_triangles": 3*max(delta2, delta3) < 1+delta3,
        "exact_region": ("sufficient" if max(delta2, delta3) < 0 else
                         "excluded" if total > 1e-12 else
                         "critical_upper_bound" if boundary else "unknown"),
    }


def oracle_exact_ceiling_given_higher(n, higher_edges, rho):
    """Conditional T2 ceiling for one realized higher structure; retains overlap."""
    background = validate_rho(n, rho)
    covered = {a for edge in higher_edges for a in pairs_of(edge)}
    return exp(sum(log(max(background[a], 1-background[a])) for a in covered))


def oracle_exact_ceiling(n, rho, pi, max_states=1_048_576):
    """Enumerate higher-edge configurations, never pretend pair covers independent."""
    n = _node_count(n)
    validate_pi(n, pi)
    orders = specified_orders(pi)
    num_higher = sum(comb(n, k) for k in orders if k <= n)
    if num_higher >= max_states.bit_length() or (1 << num_higher) > max_states:
        raise ValueError("exact ceiling enumeration exceeds max_states; average conditional ceilings over independent graph draws")
    background = validate_rho(n, rho)
    higher = tuple(edge for k in orders for edge in combinations(range(n), k))
    probabilities = tuple(probability_for(pi, edge) for edge in higher)
    ceiling = 0.0
    for bits in product((0, 1), repeat=len(higher)):
        weight = prod(p if bit else 1-p for p, bit in zip(probabilities, bits))
        if weight:
            covered = {a for edge, bit in zip(higher, bits) if bit for a in pairs_of(edge)}
            ceiling += weight*prod(max(background[a], 1-background[a]) for a in covered)
    return ceiling


def exact_distribution_summary(n, rho, pi, max_order=3, max_variables=20):
    """Exhaustive independent full-H distribution and true Bayes optima.

    This helper is reserved for tiny mathematical validation, not reconstruction.
    Marginal Hamming decisions and joint MAP are evaluated separately.
    """
    n = _node_count(n)
    validate_pi(n, pi)
    if not isinstance(max_order, int) or max_order < 2:
        raise ValueError("max_order must be an integer >=2")
    num_variables = sum(comb(n, k) for k in range(2, min(n, max_order)+1))
    if num_variables > max_variables:
        raise ValueError("exhaustive validation exceeds max_variables")
    background = validate_rho(n, rho)
    pairs = all_pairs(n)
    higher = tuple(e for k in range(3, min(n, max_order)+1) for e in combinations(range(n), k))
    candidates = pairs + higher
    probabilities = tuple(background[e] if len(e) == 2 else probability_for(pi, e) for e in candidates)
    pair_id = {a: i for i, a in enumerate(pairs)}
    masks = tuple(sum(1 << pair_id[a] for a in pairs_of(e)) for e in candidates)
    graph_count = 1 << len(pairs)
    graph_mass = np.zeros(graph_count)
    inclusion_mass = np.zeros((graph_count, len(candidates)))
    joint_max_mass = np.zeros(graph_count)
    expected_hidden = expected_false = oracle_risk2 = ceiling = 0.0
    oracle_risk_high = {k: 0.0 for k in range(3, max_order+1)}
    for bits in product((0, 1), repeat=len(candidates)):
        weight = prod(p if bit else 1-p for p, bit in zip(probabilities, bits))
        if not weight:
            continue
        graph_mask = high_mask = 0
        cover_count = dict.fromkeys(pairs, 0)
        for e, mask, bit in zip(candidates, masks, bits):
            if bit:
                graph_mask |= mask
                if len(e) >= 3:
                    high_mask |= mask
                    for a in pairs_of(e):
                        cover_count[a] += 1
        graph_mass[graph_mask] += weight
        inclusion_mass[graph_mask] += weight*np.asarray(bits)
        joint_max_mass[graph_mask] = max(joint_max_mass[graph_mask], weight)
        expected_hidden += weight*sum(bits[i] for i in range(len(pairs)) if high_mask & (1 << i))
        covered = tuple(a for a in pairs if cover_count[a])
        oracle_risk2 += weight*sum(min(background[a], 1-background[a]) for a in covered)
        ceiling += weight*prod(max(background[a], 1-background[a]) for a in covered)
        for i, e in enumerate(candidates[len(pairs):], start=len(pairs)):
            if len(e) == 3 and not bits[i] and graph_mask & masks[i] == masks[i]:
                expected_false += weight
            uncovered_without_e = tuple(a for a in pairs_of(e) if cover_count[a] - bits[i] == 0)
            v = prod(background[a] for a in uncovered_without_e)
            pe = probabilities[i]
            oracle_risk_high[len(e)] += weight*min(pe, (1-pe)*v)
    bayes_by_order = {}
    for k in range(2, max_order+1):
        indices = [i for i, e in enumerate(candidates) if len(e) == k]
        bayes_by_order[str(k)] = float(sum(np.minimum(inclusion_mass[:, i], graph_mass-inclusion_mass[:, i]).sum() for i in indices))
    positive = graph_mass > 0
    conditional = np.zeros_like(inclusion_mass)
    conditional[positive] = inclusion_mass[positive] / graph_mass[positive, None]
    return {
        "n": n, "max_order": max_order, "num_variables": len(candidates),
        "num_states": 1 << len(candidates), "num_graphs_positive": int(positive.sum()),
        "probability_sum": float(graph_mass.sum()),
        "bayes_risk2": bayes_by_order.get("2", 0.0),
        "bayes_risk3": bayes_by_order.get("3", 0.0),
        "bayes_risk_by_order": bayes_by_order,
        "bayes_joint_exact": float(joint_max_mass.sum()),
        "oracle_risk2": float(oracle_risk2),
        "oracle_risk3_coord": float(oracle_risk_high.get(3, 0.0)),
        "oracle_risk_by_order": oracle_risk_high,
        "oracle_exact2": float(ceiling),
        "hidden2": float(expected_hidden), "false3": float(expected_false),
        "candidates": candidates, "graph_mass": graph_mass,
        "inclusion_mass": inclusion_mass, "posterior_inclusion": conditional,
    }
