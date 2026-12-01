"""Deterministic graph-only reference estimators, with explicit definitions."""
from itertools import combinations
from .data import Graph, pairs_of
from .candidates import enumerate_candidates


def reconstruct_baseline(graph, name, max_order=3):
    if not isinstance(graph, Graph):
        raise TypeError("graph must be a validated Graph")
    name = str(name).lower()
    if name == "pairwise":
        return set(graph.edges)
    if name == "triangles_residual":
        if max_order != 3:
            raise ValueError("Triangles+Residual is defined only for max_order=3")
        triples = set(enumerate_candidates(graph, 3, None).candidates)
        covered = {a for e in triples for a in pairs_of(e)}
        return triples | (set(graph.edges) - covered)
    if name == "all_cliques":
        return set(graph.edges) | set(enumerate_candidates(graph, max_order, None).candidates)
    if name in {"maximal_cliques", "r7_maximal"}:
        import networkx as nx
        if max_order < 2:
            raise ValueError("max_order must be >=2")
        if name == "r7_maximal" and max_order < 3:
            raise ValueError("R7 targets size k>=3 and does not add dyad residuals")
        net = nx.Graph()
        net.add_nodes_from(range(graph.n))
        net.add_edges_from(graph.edges)
        result = set()
        for clique in nx.find_cliques(net):
            clique = tuple(sorted(clique))
            if name == "r7_maximal":
                if len(clique) == max_order:
                    result.add(clique)
            elif len(clique) >= 2:
                # Capped maximal: all maximal cliques in the size<=L family.
                result.update(combinations(clique, min(len(clique), max_order)))
        return result
    raise ValueError(f"unknown baseline: {name}")
