"""Validated simple hypergraphs and explicit random-generation mechanisms."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import comb, isfinite
from numbers import Integral, Real
from collections.abc import Mapping


def _node_count(n):
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 0:
        raise ValueError("n must be a nonnegative integer")
    return int(n)


def _canonical_edges(n, edges, pair_only=False):
    canonical = set()
    for raw in edges:
        nodes = tuple(raw)
        if any(isinstance(x, bool) or not isinstance(x, Integral) for x in nodes):
            raise ValueError("node identifiers must be integers")
        edge = tuple(sorted(int(x) for x in nodes))
        if len(edge) < 2 or (pair_only and len(edge) != 2):
            raise ValueError("graph edges have size 2; hyperedges have size at least 2")
        if len(set(edge)) != len(edge):
            raise ValueError("repeated nodes and self-loops are forbidden")
        if edge[0] < 0 or edge[-1] >= n:
            raise ValueError("node identifier outside [0,n)")
        canonical.add(edge)
    return frozenset(canonical)


@dataclass(frozen=True)
class Graph:
    n: int
    edges: frozenset[tuple[int, int]]

    def __post_init__(self):
        object.__setattr__(self, "n", _node_count(self.n))
        object.__setattr__(self, "edges", _canonical_edges(self.n, self.edges, True))


@dataclass(frozen=True)
class Hypergraph:
    n: int
    edges: frozenset[tuple[int, ...]]

    def __post_init__(self):
        object.__setattr__(self, "n", _node_count(self.n))
        object.__setattr__(self, "edges", _canonical_edges(self.n, self.edges))


def all_pairs(n):
    return tuple(combinations(range(_node_count(n)), 2))


def pairs_of(edge):
    nodes = tuple(edge)
    if len(nodes) < 2 or len(set(nodes)) != len(nodes):
        raise ValueError("a hyperedge needs at least two distinct nodes")
    return tuple(combinations(sorted(nodes), 2))


def probability(value, name="probability"):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number in [0,1]")
    value = float(value)
    if not isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be a finite number in [0,1]")
    return value


def probability_for(spec, edge, default=0.0):
    """Read a scalar or a tuple/size keyed probability specification."""
    if isinstance(spec, Mapping):
        value = spec.get(tuple(edge), spec.get(len(edge), default))
    else:
        value = spec
    return probability(value)


def validate_rho(n, rho):
    pairs = all_pairs(n)
    if isinstance(rho, Mapping):
        missing = [a for a in pairs if a not in rho and 2 not in rho]
        if missing:
            raise ValueError(f"background probability missing for pair {missing[0]}")
    return {a: probability_for(rho, a) for a in pairs}


def specified_orders(pi, default=3):
    if not isinstance(pi, Mapping):
        probability(pi)
        return (default,)
    orders = set()
    for key, value in pi.items():
        probability(value)
        if isinstance(key, Integral) and not isinstance(key, bool):
            order = int(key)
        elif isinstance(key, tuple):
            order = len(key)
        else:
            raise ValueError("pi keys must be integer sizes or canonical hyperedge tuples")
        if order < 3:
            raise ValueError("high-order probabilities must have size >=3")
        orders.add(order)
    return tuple(sorted(orders))


def validate_pi(n, pi):
    """Validate tuple keys even when their prior probability is zero."""
    specified_orders(pi)
    if isinstance(pi, Mapping):
        for key in pi:
            if isinstance(key, tuple):
                canonical = next(iter(_canonical_edges(n, (key,))))
                if len(key) < 3 or canonical != key:
                    raise ValueError("pi tuple keys must be canonical higher hyperedges")
    return pi


def project(h):
    if not isinstance(h, Hypergraph):
        raise TypeError("project expects a Hypergraph")
    counts = {}
    for edge in h.edges:
        for pair in pairs_of(edge):
            counts[pair] = counts.get(pair, 0) + 1
    return Graph(h.n, counts), counts


def _randbelow(rng, upper):
    """Uniform integer without requiring an array or int64 population."""
    if upper <= 0:
        raise ValueError("upper must be positive")
    if upper <= (1 << 63) - 1:
        return int(rng.integers(upper))
    length = (upper.bit_length() + 7) // 8
    mask = (1 << upper.bit_length()) - 1
    while True:
        value = int.from_bytes(rng.bytes(length), "little") & mask
        if value < upper:
            return value


def sample_indices(total, count, rng):
    """Floyd sampling: O(count) storage, irrespective of population size."""
    if not 0 <= count <= total:
        raise ValueError("invalid sample size")
    chosen = set()
    for j in range(total - count, total):
        value = _randbelow(rng, j + 1)
        chosen.add(j if value in chosen else value)
    return tuple(sorted(chosen))


def combination_unrank(n, k, rank):
    """Lexicographic combinatorial unranking, with O(k log n) searches."""
    n = _node_count(n)
    if not isinstance(k, Integral) or not 0 <= k <= n or not 0 <= rank < comb(n, k):
        raise ValueError("invalid combination index")
    result, start = [], 0
    for remaining in range(k, 0, -1):
        total = comb(n - start, remaining)
        lo, hi = start, n - remaining
        while lo < hi:
            mid = (lo + hi + 1) // 2
            skipped = total - comb(n - mid, remaining)
            if skipped <= rank:
                lo = mid
            else:
                hi = mid - 1
        rank -= total - comb(n - lo, remaining)
        result.append(lo)
        start = lo + 1
    return tuple(result)


def _sample_order(n, k, p, rng):
    total = comb(n, k) if k <= n else 0
    p = probability(p)
    if total == 0 or p == 0:
        return set()
    if total > (1 << 63) - 1:
        raise ValueError("binomial population exceeds int64; use a smaller n/order")
    count = total if p == 1 else int(rng.binomial(total, p))
    return {combination_unrank(n, k, i) for i in sample_indices(total, count, rng)}


def sample_uniform(n, p_by_size, rng):
    n = _node_count(n)
    if not isinstance(p_by_size, Mapping):
        raise ValueError("p_by_size must map hyperedge sizes to probabilities")
    edges = set()
    for k, p in p_by_size.items():
        if isinstance(k, bool) or not isinstance(k, Integral) or k < 2:
            raise ValueError("hyperedge size must be an integer >=2")
        edges.update(_sample_order(n, int(k), p, rng))
    return Hypergraph(n, edges)


def sample_heterogeneous(n, rho, pi, rng):
    """Exact independent Bernoulli draws; no fixed-count approximation."""
    n = _node_count(n)
    background = validate_rho(n, rho)
    validate_pi(n, pi)
    edges = {a for a, p in background.items() if rng.random() < p}
    for k in specified_orders(pi):
        if not isinstance(pi, Mapping) or (k in pi and not any(isinstance(e, tuple) and len(e) == k for e in pi)):
            edges.update(_sample_order(n, k, probability_for(pi, tuple(range(k))), rng))
        else:
            for edge in combinations(range(n), k):
                if rng.random() < probability_for(pi, edge):
                    edges.add(edge)
    return Hypergraph(n, edges)


class ControlledGenerationError(ValueError):
    """Requested controlled counts cannot be achieved within the fixed budget."""


def sample_controlled(n, m2, m3, kind, strength, rng):
    """S1--S4 fixed-count stress tests, explicitly outside the S0 law."""
    n = _node_count(n)
    for count, size in ((m2, 2), (m3, 3)):
        if isinstance(count, bool) or not isinstance(count, Integral) or not 0 <= count <= comb(n, size):
            raise ControlledGenerationError("requested counts exceed candidate capacity")
    strength = probability(strength, "strength")
    aliases = {"s1": "low_overlap", "s2": "high_overlap", "s3": "nested", "s4": "false_clique"}
    kind = aliases.get(str(kind).lower(), str(kind).lower())
    if kind not in {"low_overlap", "high_overlap", "nested", "false_clique"}:
        raise ValueError("kind must be S1/S2/S3/S4 or a documented descriptive name")
    triples, covered = set(), set()
    attempts, limit = 0, max(1000, 100 * (m2 + m3 + 1))
    while len(triples) < m3 and attempts < limit:
        attempts += 1
        if kind == "high_overlap" and triples and rng.random() < strength:
            anchor = tuple(sorted(triples))[_randbelow(rng, len(triples))]
            pair = pairs_of(anchor)[_randbelow(rng, 3)]
            third = _randbelow(rng, n)
            if third in pair:
                continue
            edge = tuple(sorted((*pair, third)))
        else:
            edge = combination_unrank(n, 3, _randbelow(rng, comb(n, 3)))
        if edge in triples or (kind == "low_overlap" and covered.intersection(pairs_of(edge))):
            continue
        triples.add(edge)
        covered.update(pairs_of(edge))
    if len(triples) != m3:
        raise ControlledGenerationError("controlled triple generation exhausted its attempt budget")
    pairs = all_pairs(n)
    if kind == "nested":
        target_nested = int(round(strength * m2))
        inside, outside = tuple(sorted(covered)), tuple(a for a in pairs if a not in covered)
        if target_nested > len(inside) or m2 - target_nested > len(outside):
            raise ControlledGenerationError("requested nested/exterior dyad counts are infeasible")
        dyads = {inside[i] for i in sample_indices(len(inside), target_nested, rng)}
        dyads.update(outside[i] for i in sample_indices(len(outside), m2 - target_nested, rng))
    elif kind == "false_clique":
        dyads, planted = set(), set()
        target = int(round(strength * (m2 // 3)))
        attempts = 0
        while len(planted) < target and attempts < limit:
            attempts += 1
            edge = combination_unrank(n, 3, _randbelow(rng, comb(n, 3)))
            edge_pairs = set(pairs_of(edge))
            if edge in triples or edge in planted or dyads.intersection(edge_pairs):
                continue
            planted.add(edge)
            dyads.update(edge_pairs)
        if len(planted) != target:
            raise ControlledGenerationError("false-clique planting exhausted its attempt budget")
        remaining = tuple(a for a in pairs if a not in dyads)
        dyads.update(remaining[i] for i in sample_indices(len(remaining), m2 - len(dyads), rng))
    else:
        dyads = {combination_unrank(n, 2, i) for i in sample_indices(comb(n, 2), m2, rng)}
    return Hypergraph(n, dyads | triples)
