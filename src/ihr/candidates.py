"""Complete bounded-order clique candidates and conditional components."""
from dataclasses import dataclass
from numbers import Integral
from .data import Graph, pairs_of


@dataclass(frozen=True)
class CandidateIndex:
    candidates: tuple
    components: tuple
    truncated: bool
    status: str
    pair_to_candidates: dict


def enumerate_candidates(graph, max_order=3, max_candidates=100000):
    if not isinstance(graph, Graph):
        raise TypeError("graph must be a validated Graph")
    if isinstance(max_order, bool) or not isinstance(max_order, Integral) or max_order < 2:
        raise ValueError("max_order must be an integer >=2")
    if max_candidates is not None and (isinstance(max_candidates, bool) or not isinstance(max_candidates, Integral) or max_candidates < 0):
        raise ValueError("max_candidates must be None or a nonnegative integer")
    adjacency = [set() for _ in range(graph.n)]
    for i, j in graph.edges:
        adjacency[i].add(j)
        adjacency[j].add(i)
    found, truncated = [], False

    def visit(prefix, extension):
        nonlocal truncated
        if truncated:
            return
        for pos, node in enumerate(extension):
            clique = prefix + (node,)
            if len(clique) >= 3:
                if max_candidates is not None and len(found) >= max_candidates:
                    truncated = True
                    return
                found.append(clique)
            if len(clique) < max_order:
                tail = tuple(v for v in extension[pos + 1:] if v in adjacency[node])
                visit(clique, tail)
            if truncated:
                return

    if max_order >= 3:
        visit((), tuple(range(graph.n)))
    candidates = tuple(sorted(found))
    incidence = {}
    parent = list(range(len(candidates)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, edge in enumerate(candidates):
        for pair in pairs_of(edge):
            ids = incidence.setdefault(pair, [])
            if ids:
                parent[find(i)] = find(ids[0])
            ids.append(i)
    groups = {}
    for i in range(len(candidates)):
        groups.setdefault(find(i), []).append(i)
    components = tuple(sorted((tuple(ids) for ids in groups.values()), key=lambda ids: ids[0]))
    return CandidateIndex(candidates, components, truncated,
                          "truncated" if truncated else "complete",
                          {a: tuple(ids) for a, ids in sorted(incidence.items())})
