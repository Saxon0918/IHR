"""Exact labelled-degree beta-null references; no edge-swap approximations.

Monte Carlo ranks, when requested, sample independently with replacement from
the complete enumerated pool. Rejection concerns this dyadic beta null and is
not a proof that physical higher-order events exist.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from numbers import Integral
import time

import numpy as np

from .data import Graph, all_pairs


class ConditionalNullLimit(RuntimeError):
    """The exact labelled-graph pool exceeds the declared reference budget."""


def _settings(config):
    if config is not None and not isinstance(config, Mapping):
        raise TypeError("config must be a public mapping")
    settings = {"max_n": 6, "max_graphs": 1 << 16, "time_limit": 30.0,
                "method": "exact", "mc_samples": 1000} | dict(config or {})
    unknown = set(settings) - {"max_n", "max_graphs", "time_limit", "method", "mc_samples"}
    if unknown:
        raise ValueError(f"Unknown conditional-null public settings: {sorted(unknown)}")
    for key in ("max_n", "max_graphs", "mc_samples"):
        value = settings[key]
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{key} must be a positive integer")
        settings[key] = int(value)
    if settings["method"] not in {"exact", "iid_uniform_mc"}:
        raise ValueError("method must be exact or iid_uniform_mc; swaps have no exact certificate")
    settings["time_limit"] = float(settings["time_limit"])
    if not math.isfinite(settings["time_limit"]) or settings["time_limit"] <= 0:
        raise ValueError("time_limit must be finite and positive")
    return settings


def _stats(n, pairs, code):
    degrees = [0] * n
    neighbors = [set() for _ in range(n)]
    selected = []
    for i, (u, v) in enumerate(pairs):
        if code & (1 << i):
            degrees[u] += 1
            degrees[v] += 1
            neighbors[u].add(v)
            neighbors[v].add(u)
            selected.append((u, v))
    triangles = sum(len(neighbors[u] & neighbors[v]) for u, v in selected) // 3
    return tuple(degrees), triangles, selected


@dataclass(frozen=True)
class ExactDegreeDistribution:
    degree_sequence: tuple
    graphs: tuple
    triangle_counts: np.ndarray
    probabilities: np.ndarray
    diagnostics: dict


def exact_degree_distribution(graph, config=None):
    """All simple labelled graphs with exactly the input's labelled degrees."""
    if not isinstance(graph, Graph):
        raise TypeError("graph must be a Graph")
    settings, started = _settings(config), time.perf_counter()
    if graph.n > settings["max_n"]:
        raise ConditionalNullLimit(f"Exact degree pool n={graph.n} exceeds max_n={settings['max_n']}")
    count = 1 << math.comb(graph.n, 2)
    if count > settings["max_graphs"]:
        raise ConditionalNullLimit(f"Exact degree pool budget exceeded: n={graph.n}, graphs={count}")
    pairs = all_pairs(graph.n)
    deadline = started + settings["time_limit"]
    degrees = tuple(sum(i in edge for edge in graph.edges) for i in range(graph.n))
    graphs, triangles = [], []
    for code in range(count):
        if code % 256 == 0 and time.perf_counter() >= deadline:
            raise ConditionalNullLimit("Exact degree-pool enumeration time limit")
        candidate_degrees, t, edges = _stats(graph.n, pairs, code)
        if candidate_degrees == degrees:
            graphs.append(Graph(graph.n, edges))
            triangles.append(t)
    if not graphs:
        raise RuntimeError("Input graph must belong to its own labelled degree pool")
    values = np.asarray(triangles, dtype=np.int64)
    probabilities = np.full(len(graphs), 1.0 / len(graphs))
    values.setflags(write=False)
    probabilities.setflags(write=False)
    return ExactDegreeDistribution(degrees, tuple(graphs), values, probabilities,
        {"status": "complete", "enumerated_all_simple_graphs": count,
         "pool_size": len(graphs), "labelled_degrees": True,
         "sampling_model": "uniform_complete_labelled_degree_pool", "wall_seconds": time.perf_counter() - started})


def conditional_null_test(graph, config=None, rng=None):
    """Conservative upper-tail T test, exact or independent-uniform MC ranks."""
    settings = _settings(config)
    pool = exact_degree_distribution(graph, settings)
    pairs = all_pairs(graph.n)
    code = sum(1 << i for i, edge in enumerate(pairs) if edge in graph.edges)
    _, observed, _ = _stats(graph.n, pairs, code)
    exceedances = int(np.sum(pool.triangle_counts >= observed))
    exact_p = exceedances / len(pool.graphs)
    result = {"status": "complete", "method": settings["method"], "statistic": "triangle_count",
              "observed_statistic": observed, "degree_sequence": pool.degree_sequence,
              "pool_size": len(pool.graphs), "ties": "greater_than_or_equal_conservative",
              "exact_p_value": exact_p, "p_value": exact_p, "exact_tail_graphs": exceedances,
              "null_hypothesis": "independent_logistic_beta_dyads_conditional_on_labelled_degree_sequence",
              "higher_order_truth_inferred_from_rejection": False, "diagnostics": pool.diagnostics}
    if settings["method"] == "iid_uniform_mc":
        if not isinstance(rng, np.random.Generator):
            raise TypeError("iid_uniform_mc requires an explicit numpy.random.Generator")
        ids = rng.integers(0, len(pool.graphs), size=settings["mc_samples"])
        simulated = pool.triangle_counts[ids]
        count = int(np.sum(simulated >= observed))
        result.update(p_value=(1 + count) / (1 + len(simulated)), mc_samples=len(simulated),
                      mc_tail_count=count, sampled_pool_indices=ids.tolist(),
                      sampling="independent_uniform_with_replacement_from_complete_pool",
                      p_value_is_plus_one_rank=True)
    return result
