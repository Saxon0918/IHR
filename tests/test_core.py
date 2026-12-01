from itertools import combinations, product
from math import comb

import numpy as np
import pytest

from ihr.data import (Graph, Hypergraph, all_pairs, pairs_of, project,
                      combination_unrank, sample_indices, sample_uniform,
                      sample_heterogeneous, sample_controlled, ControlledGenerationError)
from ihr.candidates import enumerate_candidates
from ihr.baselines import reconstruct_baseline


def test_validation_canonicalization_and_isolates():
    h = Hypergraph(5, [(2, 0, 1), (0, 1, 2), (1, 0)])
    assert h.edges == {(0, 1, 2), (0, 1)}
    g, counts = project(h)
    assert g.n == 5 and g.edges == {(0, 1), (0, 2), (1, 2)}
    assert counts == {(0, 1): 2, (0, 2): 1, (1, 2): 1}
    for n, edges in [(2, [(0, 0)]), (3, [(0, 1, 1)]), (2, [(-1, 0)]),
                     (2, [(0, 2)]), (2, [(0,)]), (3, [(0, 1.0)]), (-1, []),
                     (True, []), (2, [(False, 1)])]:
        with pytest.raises(ValueError):
            Hypergraph(n, edges)
    with pytest.raises(ValueError):
        Graph(3, [(0, 1, 2)])
    assert project(Hypergraph(4, []))[0] == Graph(4, [])


def test_projection_equivalence_and_hidden_not_necessarily_nested():
    triangle = Hypergraph(3, [(0, 1, 2)])
    dyads = Hypergraph(3, all_pairs(3))
    assert project(triangle) == project(dyads)
    assert project(Hypergraph(3, [(0, 1, 2), (0, 1)]))[0] == project(triangle)[0]
    # A triple can be hidden by three other triples, with no containing edge.
    support = {(0, 1, 3), (0, 2, 4), (1, 2, 5)}
    assert project(Hypergraph(6, support))[0] == project(Hypergraph(6, support | {(0, 1, 2)}))[0]


def test_combination_unranking_and_floyd_without_population_array():
    for n in range(9):
        for k in range(n+1):
            assert tuple(combination_unrank(n, k, i) for i in range(comb(n, k))) == tuple(combinations(range(n), k))
    rng = np.random.default_rng(102)
    indices = sample_indices(10**25, 50, rng)
    assert len(indices) == len(set(indices)) == 50
    assert min(indices) >= 0 and max(indices) < 10**25


def test_uniform_and_heterogeneous_boundary_probabilities():
    rng = np.random.default_rng(3)
    assert sample_uniform(5, {2: 0, 3: 0}, rng) == Hypergraph(5, [])
    h = sample_uniform(4, {2: 1, 3: 1}, rng)
    assert len(h.edges) == 10
    assert sample_uniform(3, {5: 1}, rng) == Hypergraph(3, [])
    rho = {a: float(a == (0, 1)) for a in all_pairs(4)}
    pi = {(0, 1, 2): 1, (0, 1, 3): 0, (0, 2, 3): 0, (1, 2, 3): 0}
    assert sample_heterogeneous(4, rho, pi, rng).edges == {(0, 1), (0, 1, 2)}
    for p in (-0.01, 1.01, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            sample_uniform(4, {3: p}, rng)
    with pytest.raises(ValueError):
        sample_uniform(4, {1: .2}, rng)
    with pytest.raises(ValueError):
        sample_heterogeneous(4, {(0, 1): .2}, {3: .2}, rng)
    with pytest.raises(ValueError):
        sample_heterogeneous(4, .2, {(0, 0, 1): .2}, rng)


def test_bernoulli_generation_not_fixed_count():
    rng = np.random.default_rng(888)
    samples = [sample_uniform(7, {2: .23, 3: .11}, rng) for _ in range(3000)]
    counts2 = np.asarray([sum(len(e) == 2 for e in h.edges) for h in samples])
    counts3 = np.asarray([sum(len(e) == 3 for e in h.edges) for h in samples])
    # Five standard errors, with a fixed independent-instance seed.
    for counts, population, p in [(counts2, 21, .23), (counts3, 35, .11)]:
        stderr = np.sqrt(population*p*(1-p)/len(samples))
        assert abs(counts.mean()-population*p) < 5*stderr
        assert abs(counts.var()-population*p*(1-p)) < .3
        assert len(set(counts)) > 5


def test_complete_candidates_components_and_explicit_truncation():
    g = Graph(5, set(pairs_of((0, 1, 2))) | set(pairs_of((0, 3, 4))))
    ci = enumerate_candidates(g)
    assert ci.candidates == ((0, 1, 2), (0, 3, 4))
    assert ci.components == ((0,), (1,))  # Sharing only a node is independent.
    assert ci.status == "complete" and not ci.truncated
    ci = enumerate_candidates(Graph(4, all_pairs(4)), 4)
    assert len(ci.candidates) == 5 and ci.components == ((0, 1, 2, 3, 4),)
    assert all(e in ci.candidates for e in combinations(range(4), 3))
    assert enumerate_candidates(Graph(4, all_pairs(4)), 3, 4).status == "complete"
    capped = enumerate_candidates(Graph(4, all_pairs(4)), 4, 4)
    assert capped.truncated and capped.status == "truncated" and len(capped.candidates) == 4
    assert enumerate_candidates(Graph(4, all_pairs(4)), 3, 0).truncated
    assert not enumerate_candidates(Graph(4, []), 3, 0).truncated
    assert enumerate_candidates(Graph(4, all_pairs(4)), 2).candidates == ()
    with pytest.raises(ValueError):
        enumerate_candidates(g, 3, -1)


def test_baseline_definitions_and_t5_deterministic_properties():
    g = Graph(4, all_pairs(4))
    assert reconstruct_baseline(g, "pairwise") == set(all_pairs(4))
    assert len(reconstruct_baseline(g, "all_cliques", 4)) == 11
    assert reconstruct_baseline(g, "maximal_cliques", 3) == set(combinations(range(4), 3))
    assert reconstruct_baseline(g, "r7_maximal", 3) == set()
    assert reconstruct_baseline(g, "r7_maximal", 4) == {(0, 1, 2, 3)}
    candidates = all_pairs(4) + tuple(combinations(range(4), 3))
    for bits in product((0, 1), repeat=10):
        h = Hypergraph(4, [e for e, present in zip(candidates, bits) if present])
        observed, _ = project(h)
        prediction = reconstruct_baseline(observed, "triangles_residual")
        assert {e for e in h.edges if len(e) == 3} <= prediction  # FN3=0
        assert {e for e in prediction if len(e) == 2} <= h.edges  # FP2=0
        assert project(Hypergraph(4, prediction))[0] == observed


def test_controlled_generators_and_explicit_failures():
    for kind in ("S1", "S2", "S3", "S4"):
        h = sample_controlled(20, 12, 6, kind, .5, np.random.default_rng(21))
        assert sum(len(e) == 2 for e in h.edges) == 12
        assert sum(len(e) == 3 for e in h.edges) == 6
        if kind == "S1":
            _, counts = project(Hypergraph(20, [e for e in h.edges if len(e) == 3]))
            assert max(counts.values()) == 1
        if kind == "S3":
            _, counts = project(Hypergraph(20, [e for e in h.edges if len(e) == 3]))
            assert sum(len(e) == 2 and e in counts for e in h.edges) == 6
    with pytest.raises(ControlledGenerationError):
        sample_controlled(4, 0, 2, "S1", .5, np.random.default_rng(2))
    with pytest.raises(ControlledGenerationError):
        sample_controlled(4, 6, 1, "S3", 0, np.random.default_rng(2))
