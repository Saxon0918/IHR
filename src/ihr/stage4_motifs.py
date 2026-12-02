"""Finite fixed-background motif probabilities for Stage-4 S0.

These are conditional-on-effects identities, not fitted graph-only estimates.
Inclusion-exclusion is a bounded reference and exposes cancellation/range
diagnostics; its floating-point result is never silently clipped to [0, 1].
"""
from __future__ import annotations

from collections.abc import Mapping
from itertools import combinations
import math
from numbers import Integral

import numpy as np

from .data import Graph, probability, validate_rho


def _n(n):
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 3:
        raise ValueError("Stage-4 triadic model requires integer n>=3")
    return int(n)


def _edges(n, edges):
    # Graph validates labels and endpoints and canonicalizes undirected pairs.
    return tuple(sorted(Graph(n, edges).edges))


def triad_coverage_count(n, absent_edges):
    """Number of distinct triples covering at least one absent ordinary edge."""
    n = _n(n)
    edges = _edges(n, absent_edges)
    vertices = set().union(*map(set, edges)) if edges else set()
    edge_set = set(edges)
    internal = sum(any(a in edge_set for a in combinations(e, 2))
                   for e in combinations(sorted(vertices), 3))
    return (n - len(vertices)) * len(edges) + internal


def conditional_absence_probability(n, absent_edges, rho, pi):
    """P(G_a=0 for all a in F | fixed background probabilities).

    ``rho`` is a scalar or the existing complete pair/size-keyed specification.
    A finite log probability distinguishes underflow from genuine zero support.
    """
    n, pi = _n(n), probability(pi, "pi")
    edges, background = _edges(n, absent_edges), validate_rho(n, rho)
    covered = triad_coverage_count(n, edges)
    zero = any(background[a] == 1 for a in edges) or (pi == 1 and covered > 0)
    logp = -math.inf if zero else math.fsum(math.log1p(-background[a]) for a in edges)
    if not zero and covered and pi:
        logp += covered * math.log1p(-pi)
    value = 0.0 if zero else math.exp(logp)
    return {"probability": value, "log_probability": logp,
            "status": "underflow" if value == 0 and not zero else "complete",
            "zero_support": zero, "covered_triples": covered,
            "absent_edges": edges, "conditional_on_fixed_background": True}


def conditional_motif_probability(n, present_edges, absent_edges, rho, pi, *,
                                  max_terms=4096, cancellation_tolerance=1e-10):
    """Bounded inclusion-exclusion for disjoint present/absent edge constraints.

    The returned roundoff indicator is a conservative *diagnostic*, not a
    certified numerical error bound. ``cancellation_tolerance`` is relative;
    the absolute indicator, raw value and range violation are also exposed.
    A resource-limited call has probability=None and evaluates no terms.
    """
    n, pi = _n(n), probability(pi, "pi")
    present, absent = _edges(n, present_edges), _edges(n, absent_edges)
    background = validate_rho(n, rho)
    if isinstance(max_terms, bool) or not isinstance(max_terms, Integral) or max_terms < 1:
        raise ValueError("max_terms must be a positive integer")
    tolerance = float(cancellation_tolerance)
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("cancellation_tolerance must be finite and positive")
    count = 1 << len(present)
    base = {"conditional_on_fixed_background": True, "present_edges": present,
            "absent_edges": absent, "requested_terms": count, "evaluated_terms": 0,
            "roundoff_indicator_is_certified_bound": False}
    contradictory = bool(set(present).intersection(absent))
    impossible = contradictory or any(background[a] == 1 for a in absent)
    impossible |= bool(pi == 1 and absent)
    impossible |= bool(pi == 0 and any(background[a] == 0 for a in present))
    if impossible:
        return base | {"status": "complete", "probability": 0.0, "raw_probability": 0.0,
                       "zero_support": True, "contradictory_constraints": contradictory,
                       "range_error": 0.0, "cancellation_condition": None,
                       "absolute_roundoff_indicator": 0.0, "relative_roundoff_indicator": None}
    if count > max_terms:
        return base | {"status": "resource_limit", "probability": None,
                       "raw_probability": None, "zero_support": None,
                       "reason": f"inclusion-exclusion needs {count} terms; budget={max_terms}"}
    terms, underflowed = [], 0
    for mask in range(count):
        subset = [a for j, a in enumerate(present) if mask & (1 << j)]
        result = conditional_absence_probability(n, (*absent, *subset), background, pi)
        underflowed += result["status"] == "underflow"
        terms.append((-1 if mask.bit_count() % 2 else 1) * result["probability"])
    value, total = math.fsum(terms), math.fsum(map(abs, terms))
    absolute = 8 * np.finfo(float).eps * count * total
    condition = total / abs(value) if value else (math.inf if total else None)
    relative = absolute / abs(value) if value else (math.inf if absolute else None)
    range_error = max(0.0, -value, value - 1.0)
    warning = range_error > 0 or (relative is not None and relative > tolerance)
    status = "cancellation_warning" if warning else "underflow" if underflowed else "complete"
    return base | {"status": status, "probability": value, "raw_probability": value,
                   "zero_support": None if value == 0 else False,
                   "evaluated_terms": count, "sum_absolute_terms": total,
                   "underflowed_terms": underflowed, "range_error": range_error,
                   "cancellation_condition": condition,
                   "absolute_roundoff_indicator": absolute,
                   "relative_roundoff_indicator": relative}
