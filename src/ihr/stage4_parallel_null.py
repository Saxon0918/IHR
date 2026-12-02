"""Auditable lazy-switch parallel conditional ranks (Stage-4 S0).

The finite-sample certificate uses reversibility/exchangeability, not a mixing
claim. Branches are not iid uniform draws conditional on a fixed observed graph.
Their individual *unconditional* null marginals are uniform in the degree pool.
Only one predeclared deterministic graph statistic is accepted per test.
"""
from __future__ import annotations

from bisect import insort
from collections import Counter, OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations
import math
from numbers import Integral, Real
import time

import numpy as np
from scipy.stats import binom

from .conditional_null import exact_degree_distribution
from .data import Graph, probability
from .io import content_hash


KERNEL_VERSION = "stage4_lazy_half_uniform_edge_pair_two_matchings_v1"
_TRANSITION_CACHE = OrderedDict()
_POWER_CACHE = OrderedDict()


def clear_transition_cache():
    """Clear bounded degree-pool and K^L caches (useful for timing audits)."""
    _TRANSITION_CACHE.clear()
    _POWER_CACHE.clear()


def _put_cache(cache, key, value):
    cache[key] = value
    cache.move_to_end(key)
    # Independent caps: at most 64 MiB for each cache and 2,048 degree keys.
    def size(item):
        return item.matrix.nbytes if isinstance(item, ExactTransitionMatrix) else item.nbytes
    while len(cache) > 2048 or sum(size(item) for item in cache.values()) > 64 * 2**20:
        cache.popitem(last=False)


class ParallelNullLimit(RuntimeError):
    """A declared exact-reference or total-proposal budget was exceeded."""


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _graph(graph):
    if not isinstance(graph, Graph):
        raise TypeError("graph must be a Graph")
    return graph


def _degrees(graph):
    values = [0] * graph.n
    for a, b in graph.edges:
        values[a] += 1
        values[b] += 1
    return tuple(values)


def _hash(graph):
    return content_hash({"n": graph.n, "edges": sorted(graph.edges)})


def triangle_count(graph):
    """Deterministic upper-tail statistic, retaining isolated vertex labels."""
    _graph(graph)
    neighbors = [set() for _ in range(graph.n)]
    for a, b in graph.edges:
        neighbors[a].add(b)
        neighbors[b].add(a)
    return sum(len(neighbors[a] & neighbors[b]) for a, b in graph.edges) // 3


def _statistic(statistic):
    if isinstance(statistic, str):
        if statistic != "triangle_count":
            raise ValueError("the only built-in statistic is triangle_count")
        return triangle_count
    if not callable(statistic):
        raise TypeError("exactly one predeclared callable statistic is required; multiple statistics need correction")
    return statistic


def _value(statistic, graph):
    value = statistic(graph)
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
        raise ValueError("statistic must return one finite real scalar")
    return float(value)


def _matching(edge1, edge2, option):
    a, b = edge1
    c, d = edge2
    raw = ((a, c), (b, d)) if option == 0 else ((a, d), (b, c))
    return tuple(tuple(sorted(edge)) for edge in raw)


def _advance(graph, steps, rng):
    edges, membership = sorted(graph.edges), set(graph.edges)
    counts = Counter({"proposals": steps, "lazy": 0, "invalid_shared_endpoint": 0,
                      "invalid_existing_edge": 0, "successful_switch": 0, "degenerate": 0})
    for _ in range(steps):
        if len(edges) < 2:
            counts["degenerate"] += 1
            continue
        if rng.random() < .5:
            counts["lazy"] += 1
            continue
        first = int(rng.integers(len(edges)))
        second = int(rng.integers(len(edges) - 1))
        second += second >= first
        old1, old2 = edges[first], edges[second]
        if len(set(old1 + old2)) != 4:
            counts["invalid_shared_endpoint"] += 1
            continue
        new1, new2 = _matching(old1, old2, int(rng.integers(2)))
        if new1 in membership or new2 in membership:
            counts["invalid_existing_edge"] += 1
            continue
        membership.remove(old1)
        membership.remove(old2)
        membership.update((new1, new2))
        # Canonical edge ordering also makes L switch_step calls replay an
        # internal L-step chain exactly with the same seed, not just in law.
        for index in sorted((first, second), reverse=True):
            edges.pop(index)
        insort(edges, new1)
        insort(edges, new2)
        counts["successful_switch"] += 1
    result = Graph(graph.n, membership)
    if _degrees(result) != _degrees(graph):
        raise RuntimeError("switch kernel changed labelled degrees")
    return result, dict(counts)


def switch_step(graph, rng, *, return_diagnostics=False):
    """Exactly one proposal, including every lazy or rejected transition."""
    _graph(graph)
    if not isinstance(rng, np.random.Generator):
        raise TypeError("an explicit numpy.random.Generator is required")
    result, counts = _advance(graph, 1, rng)
    return (result, counts) if return_diagnostics else result


def parallel_conditional_test(graph, statistic, chain_length, n_replicates, rng, *,
                              max_total_steps=2_000_000, statistic_name=None):
    """Besag-Clifford parallel upper-tail rank with conservative >= ties.

    L/B/statistic must be fixed before inspecting graph statistics. L may depend
    on its labelled degree sequence (for example 10*M); this interface has no
    adaptive stopping. A callable must apply the same deterministic rule to all
    branches and the observation. No uncorrected multiple-statistic API exists.
    """
    graph, statistic = _graph(graph), _statistic(statistic)
    length = _integer(chain_length, "chain_length")
    branches = _integer(n_replicates, "n_replicates", 1)
    budget = _integer(max_total_steps, "max_total_steps")
    total = (branches + 1) * length
    if total > budget or branches > 10_000:
        raise ParallelNullLimit(f"parallel design exceeds budget: {total} proposals, {branches} branches")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("an explicit numpy.random.Generator is required")
    observed = _value(statistic, graph)
    entropy = int(rng.integers(0, 1 << 63, dtype=np.int64))
    streams = np.random.SeedSequence(entropy).spawn(branches + 1)
    center, center_counts = _advance(graph, length, np.random.default_rng(streams[0]))
    values, hashes, branch_counts = [], [], []
    aggregate = Counter(center_counts)
    for stream in streams[1:]:
        endpoint, counts = _advance(center, length, np.random.default_rng(stream))
        values.append(_value(statistic, endpoint))
        hashes.append(_hash(endpoint))
        branch_counts.append(counts)
        aggregate.update(counts)
    tail = sum(value >= observed for value in values)
    equal = sum(value == observed for value in values)
    return {"status": "complete", "method": "besag_clifford_parallel_rank",
            "kernel_version": KERNEL_VERSION, "graph_hash": _hash(graph),
            "center_hash": _hash(center), "branch_hashes": hashes,
            "degree_sequence": _degrees(graph), "chain_length": length,
            "n_replicates": branches, "total_proposals": total,
            "step_counts": dict(aggregate), "center_step_counts": center_counts,
            "branch_step_counts": branch_counts,
            "root_seed_entropy": entropy,
            "center_seed": {"entropy": entropy, "spawn_key": list(streams[0].spawn_key)},
            "branch_seeds": [{"entropy": entropy, "spawn_key": list(s.spawn_key)} for s in streams[1:]],
            "statistic": statistic_name or getattr(statistic, "__name__", "predeclared_scalar"),
            "observed_statistic": observed, "replicate_statistics": values,
            "tail_count": tail, "equal_ties": equal,
            "p_value": (1 + tail) / (branches + 1),
            "ties": "greater_than_or_equal_conservative", "p_value_is_plus_one_rank": True,
            "statistic_and_design_must_be_predeclared": True,
            "multiple_statistics": "unsupported_without_external_multiplicity_correction",
            "branches_iid_uniform_given_observed_graph": False,
            "certificate": "conditional_exchangeability_given_center_under_beta_null",
            "null_hypothesis": "independent_logistic_beta_dyads_given_labelled_degrees",
            "higher_order_truth_inferred_from_rejection": False}


@dataclass(frozen=True)
class ExactTransitionMatrix:
    graphs: tuple
    matrix: np.ndarray
    degree_sequence: tuple
    diagnostics: dict


def exact_transition_matrix(graph, config=None, *, pool=None):
    """Enumerate every proposal in a complete small labelled-degree graph pool."""
    graph = _graph(graph)
    if config is not None and not isinstance(config, Mapping):
        raise TypeError("config must be a public resource mapping")
    supplied = dict(config or {})
    if "max_states" in supplied:
        if "max_graphs" in supplied and supplied["max_graphs"] != supplied["max_states"]:
            raise ValueError("max_states and max_graphs aliases disagree")
        supplied["max_graphs"] = supplied.pop("max_states")
    settings = {"max_n": 6, "max_graphs": 1 << 16, "time_limit": 30.0,
                "max_pool_size": 4096, "memory_cap_mb": 128.0} | supplied
    unknown = set(settings) - {"max_n", "max_graphs", "time_limit", "max_pool_size", "memory_cap_mb"}
    if unknown:
        raise ValueError(f"Unknown public resource settings: {sorted(unknown)}")
    limit = _integer(settings["max_pool_size"], "max_pool_size", 1)
    cap = float(settings["memory_cap_mb"])
    seconds = float(settings["time_limit"])
    if not math.isfinite(cap) or cap <= 0 or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("memory_cap_mb and time_limit must be finite and positive")
    started = time.perf_counter()
    max_n = _integer(settings["max_n"], "max_n", 1)
    max_graphs = _integer(settings["max_graphs"], "max_graphs", 1)
    degree = _degrees(graph)
    if graph.n > max_n:
        raise ParallelNullLimit("graph n exceeds the exact reference max_n")
    if pool is None and (1 << math.comb(graph.n, 2)) > max_graphs:
        raise ParallelNullLimit("complete graph scan exceeds max_states/max_graphs")
    key = (graph.n, degree)
    if pool is not None:
        graphs = tuple(pool.graphs if hasattr(pool, "graphs") else pool)
        if not graphs or any(not isinstance(g, Graph) or g.n != graph.n or _degrees(g) != degree for g in graphs):
            raise ValueError("supplied pool must contain graphs with the same labelled degree sequence")
        if len({g.edges for g in graphs}) != len(graphs) or graph.edges not in {g.edges for g in graphs}:
            raise ValueError("supplied pool must be unique and contain the observed graph")
        if len(graphs) > max_graphs:
            raise ParallelNullLimit("supplied degree pool exceeds max_states/max_graphs")
        pool_diagnostics = {"pool_size": len(graphs), "source": "caller_supplied_complete_pool",
                            "complete_enumeration_provenance_required": True}
    elif key not in _TRANSITION_CACHE:
        enumerated = exact_degree_distribution(graph, {k: settings[k] for k in ("max_n", "max_graphs", "time_limit")})
        graphs, pool_diagnostics = enumerated.graphs, enumerated.diagnostics
    else:
        graphs = _TRANSITION_CACHE[key].graphs
        pool_diagnostics = _TRANSITION_CACHE[key].diagnostics["pool_enumeration"]
    size = len(graphs)
    if size > limit or size * size * 8 > cap * 2**20:
        raise ParallelNullLimit(f"exact kernel matrix budget exceeded: pool_size={size}")
    if key in _TRANSITION_CACHE:
        cached = _TRANSITION_CACHE[key]
        if {g.edges for g in graphs} != {g.edges for g in cached.graphs}:
            raise ValueError("supplied pool disagrees with the previously verified complete pool")
        _TRANSITION_CACHE.move_to_end(key)
        return ExactTransitionMatrix(cached.graphs, cached.matrix, degree,
                                     cached.diagnostics | {"cache_hit": True})
    index = {g.edges: i for i, g in enumerate(graphs)}
    matrix = np.zeros((size, size))
    for i, source in enumerate(graphs):
        if time.perf_counter() - started > seconds:
            raise ParallelNullLimit("exact kernel audit time limit")
        edges = sorted(source.edges)
        if len(edges) < 2:
            matrix[i, i] = 1.0
            continue
        matrix[i, i] += .5
        mass = .25 / math.comb(len(edges), 2)
        for old1, old2 in combinations(edges, 2):
            for option in range(2):
                if len(set(old1 + old2)) != 4:
                    matrix[i, i] += mass
                    continue
                new1, new2 = _matching(old1, old2, option)
                if new1 in source.edges or new2 in source.edges:
                    matrix[i, i] += mass
                    continue
                target = (source.edges - {old1, old2}) | {new1, new2}
                if target not in index:
                    raise ValueError("supplied pool is incomplete: legal proposal exits its graph set")
                matrix[i, index[target]] += mass
    row_error = float(np.max(np.abs(matrix.sum(axis=1) - 1)))
    symmetry = float(np.max(np.abs(matrix - matrix.T)))
    uniform_error = float(np.max(np.abs(matrix.mean(axis=0) - 1 / size)))
    matrix.setflags(write=False)
    result = ExactTransitionMatrix(tuple(graphs), matrix, degree,
        {"status": "complete", "pool_size": size, "kernel_version": KERNEL_VERSION,
         "row_sum_error": row_error, "symmetry_error": symmetry,
         "uniform_stationarity_error": uniform_error,
         "labelled_degrees_preserved": True, "all_proposals_counted": True,
         "pool_enumeration": pool_diagnostics, "cache_hit": False,
         "wall_seconds": time.perf_counter() - started})
    _put_cache(_TRANSITION_CACHE, key, result)
    return result


def exact_parallel_rejection_probability(graph, statistic, chain_length, n_replicates,
                                          significance, config=None, *, kernel=None):
    """Finite-pool null rejection probability; no Monte Carlo or mixing claim.

    Given center y and observation x, the number of >= branches is binomial
    with probability sum_z K^L(y,z) 1{S(z)>=S(x)}. Sum this exact finite
    construction over a uniform center and its reversible observation branch.
    Floating matrix powers/CDF evaluation have separately reported diagnostics.
    """
    if config is not None and not isinstance(config, Mapping):
        raise TypeError("config must be a public resource mapping")
    unknown = set(config or {}) - {"max_n", "max_graphs", "max_states", "time_limit", "max_pool_size", "memory_cap_mb"}
    if unknown:
        raise ValueError(f"Unknown public resource settings: {sorted(unknown)}")
    seconds = float((config or {}).get("time_limit", 30.0))
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("time_limit must be finite and positive")
    started = time.perf_counter()
    statistic = _statistic(statistic)
    length = _integer(chain_length, "chain_length")
    branches = _integer(n_replicates, "n_replicates", 1)
    delta = probability(significance, "significance")
    if branches > 10_000 or length > 10_000:
        raise ParallelNullLimit("exact rank design exceeds the S0 L/B limit")
    graph = _graph(graph)
    if kernel is None:
        kernel = exact_transition_matrix(graph, config)
    elif (not isinstance(kernel, ExactTransitionMatrix) or kernel.degree_sequence != _degrees(graph)
          or graph not in kernel.graphs):
        raise ValueError("kernel must be the exact transition matrix of this labelled-degree pool")
    key = (graph.n, kernel.degree_sequence, tuple(g.edges for g in kernel.graphs), length)
    if key not in _POWER_CACHE:
        powered = np.linalg.matrix_power(kernel.matrix, length)
        powered.setflags(write=False)
        _put_cache(_POWER_CACHE, key, powered)
        transition = powered
    else:
        transition = _POWER_CACHE[key]
        _POWER_CACHE.move_to_end(key)
    values = np.asarray([_value(statistic, g) for g in kernel.graphs])
    max_exceedances = sum((1 + k) / (branches + 1) <= delta for k in range(branches + 1)) - 1
    conditional = np.zeros(len(kernel.graphs))
    # conditional[x] is the rejection chance at fixed observed graph x.
    for x, observed in enumerate(values):
        if time.perf_counter() - started > seconds:
            raise ParallelNullLimit("exact parallel rejection calculation time limit")
        tails = transition[:, values >= observed].sum(axis=1)
        # Tiny rounding excursions in a stochastic matrix are exposed below;
        # clipping is only for the numerical binomial CDF domain, not a p-value.
        tails_for_cdf = np.clip(tails, 0, 1)
        chance = binom.cdf(max_exceedances, branches, tails_for_cdf)
        conditional[x] = float(transition[x] @ chance)
    rejection = float(conditional.mean())
    errors = {"row_sum_error": float(np.max(np.abs(transition.sum(axis=1) - 1))),
              "detailed_balance_error": float(np.max(np.abs(transition - transition.T))),
              "transition_range_error": float(max(0, -transition.min(), transition.max() - 1))}
    return {"status": "complete" if max(errors.values()) <= 1e-12 else "numerical_warning",
            "rejection_probability": rejection,
            "significance": delta, "superuniform_within_numeric_tolerance": rejection <= delta + 1e-12,
            "pool_size": len(kernel.graphs), "degree_sequence": kernel.degree_sequence,
            "chain_length": length, "n_replicates": branches,
            "max_exceedances_for_rejection": max_exceedances,
            "conditional_rejection_probabilities": conditional.tolist(),
            "graph_hashes": [_hash(g) for g in kernel.graphs],
            "statistic_values": values.tolist(), "kernel_audit": kernel.diagnostics,
            "power_audit": errors, "ties": "greater_than_or_equal_conservative",
            "calculation": "finite_pool_matrix_power_and_conditional_binomial_sum",
            "floating_point_reference": True, "sampling_performed": False}
