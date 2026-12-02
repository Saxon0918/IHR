"""Graph-only uniform-model moment estimators (protocol B2 and B3).

These are finite-graph moment solutions, not heterogeneity estimators.  Raw
moments and every legalization are exposed, including nonidentifiable graphs.
"""
from __future__ import annotations

from collections.abc import Mapping
import math
import time

from scipy.optimize import brentq

from .data import Graph
from .revision_types import ParameterEstimate


def invert_population_moments(n, m, *, w=None, d=None, t=None, method="wedge"):
    """Invert valid uniform-model population moments for finite R0 checks.

    This pure analytic helper is not an estimator accepting hidden truth.
    Finite graph methods use ``estimate_moments`` and expose legalization.
    Invalid or nonidentified population inputs raise rather than being clipped.
    """
    if isinstance(n, bool) or not isinstance(n, int) or n < 3:
        raise ValueError("n must be an integer >=3")
    if method not in {"wedge", "triangle"}:
        raise ValueError("method must be wedge or triangle")
    m = float(m)
    if not math.isfinite(m) or not 0 <= m < 1:
        raise ValueError("m must lie in [0,1); saturated moments are not identified")
    upper = -math.expm1(math.log1p(-m) / (n - 2))
    if method == "wedge":
        if n < 4 or w is None or d is None:
            raise ValueError("Wedge inversion requires n>=4 and w,d")
        w, d = float(w), float(d)
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in (w, d)):
            raise ValueError("w,d must be probabilities")
        denominator = 1 - 2 * m + w
        if denominator <= 0:
            raise ValueError("Degenerate population moments")
        pi = (w - d) / denominator
    else:
        if t is None or not math.isfinite(t) or not 0 <= t <= 1:
            raise ValueError("Triangle inversion requires probability t")

        def difference(value):
            return value + (m - value) ** 3 / (1 - value) ** 2 - t

        rounding_tolerance = 8 * math.ulp(max(abs(t), abs(m ** 3)))
        if abs(difference(0.0)) <= rounding_tolerance:
            pi = 0.0
        elif abs(difference(upper)) <= 8 * math.ulp(max(abs(t), abs(upper))):
            pi = upper
        elif difference(0.0) > 0 or difference(upper) < 0:
            raise ValueError("Infeasible population triangle moments")
        else:
            pi = brentq(difference, 0.0, upper, xtol=5e-324, rtol=1e-14)
    if pi < -1e-12 or pi > upper + 1e-12:
        raise ValueError("Infeasible population moments")
    pi = min(upper, max(0.0, pi))
    rho = min(1.0, max(0.0, -math.expm1(math.log1p(-m) - (n - 2) * math.log1p(-pi))))
    return {"rho": rho, "pi": pi, "kappa3": math.comb(n - 1, 2) * pi}


def _graph_moments(graph):
    adjacency = [set() for _ in range(graph.n)]
    for i, j in graph.edges:
        adjacency[i].add(j)
        adjacency[j].add(i)
    edges = len(graph.edges)
    wedges = sum(math.comb(len(row), 2) for row in adjacency)
    disjoint = math.comb(edges, 2) - wedges
    triangles = sum(len(adjacency[i] & adjacency[j]) for i, j in graph.edges) // 3
    n = graph.n
    return {
        "edge_count": edges, "wedge_count": wedges,
        "disjoint_count": disjoint, "triangle_count": triangles,
        "m": edges / math.comb(n, 2) if n >= 2 else 0.0,
        "w": wedges / (n * math.comb(n - 1, 2)) if n >= 3 else None,
        "d": disjoint / (3 * math.comb(n, 4)) if n >= 4 else None,
        "t": triangles / math.comb(n, 3) if n >= 3 else None,
    }


def estimate_moments(graph, method="wedge", public_config=None):
    """Return PE04 (wedge) or PE05 (triangle) using only the observed Graph.

    ``public_config`` accepts ``denominator_tol`` and ``kappa3_max``.  The
    latter is an optional, prespecified strength cap; it is recorded separately
    from the density-derived legal upper bound.  Complete graphs and wedge
    inputs with fewer than four nodes return ``pi=None`` rather than choosing
    an arbitrary point in a nonidentified family.  Empty graphs have the
    explicit moment solution rho=pi=0.
    """
    started = time.perf_counter()
    if not isinstance(graph, Graph):
        raise TypeError("estimate_moments expects a Graph")
    if method not in {"wedge", "triangle"}:
        raise ValueError("method must be wedge or triangle")
    if public_config is not None and not isinstance(public_config, Mapping):
        raise TypeError("public_config must be a mapping")
    config = dict(public_config or {})
    unknown = set(config) - {"denominator_tol", "kappa3_max"}
    if unknown:
        raise ValueError(f"Unknown public moment configuration: {sorted(unknown)}")
    tolerance = float(config.get("denominator_tol", 1e-12))
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("denominator_tol must be finite and nonnegative")
    cap = config.get("kappa3_max")
    if cap is not None:
        cap = float(cap)
        if not math.isfinite(cap) or cap < 0:
            raise ValueError("kappa3_max must be finite and nonnegative")
    moments = _graph_moments(graph)
    n, m = graph.n, moments["m"]
    diagnostics = {
        "status": "complete", "converged": True,
        "convergence_reason": "moment_solution", "objective_type": f"mom_{method}",
        "objective_scale": "graph_subgraph_densities", "information_regime": "graph_only",
        "raw_moments": moments, "raw_pi": None, "denominator": None,
        "negative_raw_pi": False, "lower_clipped": False, "upper_clipped": False,
        "boundary_zero": False, "boundary_upper": False,
        "initializations": [], "initialization_seeds": [],
        "kappa3_max": cap, "density_pi_upper": None, "pi_upper": None,
    }

    def result(rho, pi, status=None):
        if status:
            diagnostics["status"] = status
            diagnostics["convergence_reason"] = status
        diagnostics["wall_seconds"] = time.perf_counter() - started
        diagnostics["boundary_zero"] = pi == 0
        diagnostics["boundary_upper"] = pi is not None and pi == diagnostics["pi_upper"]
        diagnostics["pi_legalization_delta"] = (
            pi - diagnostics["raw_pi"]
            if pi is not None and diagnostics["raw_pi"] is not None else None
        )
        return ParameterEstimate(n, "PE04" if method == "wedge" else "PE05", rho, pi,
                                 parameters={"uniform": True, "public_config": config},
                                 diagnostics=diagnostics)

    if not graph.edges:
        diagnostics["raw_pi"] = 0.0
        return result(0.0, 0.0, "empty_graph" if n >= 2 else "no_pairs")
    if n < 3:
        diagnostics["raw_pi"] = 0.0
        return result(m, 0.0, "no_higher_order_candidates")
    if m == 1:
        diagnostics["converged"] = False
        return result(1.0, None, "moment_degenerate_complete_graph")
    if method == "wedge" and n < 4:
        diagnostics["converged"] = False
        return result(m, None, "insufficient_nodes_wedge")

    density_upper = -math.expm1(math.log1p(-m) / (n - 2))
    upper = min(density_upper, cap / math.comb(n - 1, 2)) if cap is not None else density_upper
    diagnostics.update(density_pi_upper=density_upper, pi_upper=upper)
    if method == "wedge":
        denominator = 1 - 2 * m + moments["w"]
        diagnostics["denominator"] = denominator
        if denominator <= tolerance:
            diagnostics["converged"] = False
            return result(m, None, "moment_degenerate")
        raw = (moments["w"] - moments["d"]) / denominator
        diagnostics.update(raw_pi=raw, negative_raw_pi=raw < 0,
                           lower_clipped=raw < 0, upper_clipped=raw > upper)
        pi = min(upper, max(0.0, raw))
    else:
        target = moments["t"]

        def triangle_probability(pi):
            return pi + (m - pi) ** 3 / (1 - pi) ** 2

        lo_value, hi_value = triangle_probability(0.0), triangle_probability(upper)
        diagnostics.update(triangle_target=target, triangle_feasible_min=lo_value,
                           triangle_feasible_max=hi_value)
        if target < lo_value:
            pi = 0.0
            diagnostics["lower_clipped"] = True
        elif target > hi_value:
            pi = upper
            diagnostics["upper_clipped"] = True
        elif upper == 0 or target == lo_value:
            pi = 0.0
            diagnostics["raw_pi"] = pi
        elif target == hi_value:
            pi = upper
            diagnostics["raw_pi"] = pi
        else:
            pi = brentq(lambda value: triangle_probability(value) - target,
                        0.0, upper, xtol=5e-324, rtol=1e-14)
            diagnostics["raw_pi"] = pi
        diagnostics["triangle_moment_residual"] = triangle_probability(pi) - target
    rho = -math.expm1(math.log1p(-m) - (n - 2) * math.log1p(-pi))
    # Floating-point cancellation at the analytic upper bound can produce -eps.
    rho = min(1.0, max(0.0, rho))
    return result(rho, pi)
