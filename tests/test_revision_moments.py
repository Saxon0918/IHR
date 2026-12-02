"""Finite-state moment checks and graph-only boundary behavior."""
from itertools import combinations, product
import math

import pytest

from ihr.data import Graph, all_pairs, pairs_of
from ihr.moment_estimation import estimate_moments, invert_population_moments


@pytest.mark.parametrize("n,rho,pi", [(4, .15, .2), (1000, .005, 2e-6), (50, .1, 0), (20, 0, .01)])
@pytest.mark.parametrize("method", ["wedge", "triangle"])
def test_population_roundtrip_including_sparse_and_boundary_models(n, rho, pi, method):
    m = -math.expm1(math.log1p(-rho) + (n - 2) * math.log1p(-pi))
    w = m * m + (1 - m) ** 2 * pi / (1 - pi)
    r = -math.expm1(math.log1p(-rho) + (n - 3) * math.log1p(-pi))
    t = pi + (1 - pi) * r ** 3
    result = invert_population_moments(n, m, w=w, d=m * m, t=t, method=method)
    assert result["rho"] == pytest.approx(rho, abs=2e-13)
    assert result["pi"] == pytest.approx(pi, abs=1e-14)


@pytest.mark.parametrize("rho,pi", [(0.15, 0.2), (0.0, 0.1), (0.2, 0.0)])
def test_raw_graph_moments_are_unbiased_by_full_latent_enumeration(rho, pi):
    pairs = all_pairs(4)
    triples = tuple(combinations(range(4), 3))
    universe = pairs + triples
    averages = dict.fromkeys(("m", "w", "d", "t"), 0.0)
    mass = 0.0
    for bits in product((0, 1), repeat=10):
        weight = math.prod((rho if len(e) == 2 else pi) if bit else 1 - (rho if len(e) == 2 else pi)
                           for e, bit in zip(universe, bits))
        observed = {a for e, bit in zip(universe, bits) if bit for a in pairs_of(e)}
        moments = estimate_moments(Graph(4, observed)).diagnostics["raw_moments"]
        mass += weight
        for key in averages:
            averages[key] += weight * moments[key]
    m = 1 - (1 - rho) * (1 - pi) ** 2
    w = 2 * m - 1 + (1 - rho) ** 2 * (1 - pi) ** 3
    r = 1 - (1 - rho) * (1 - pi)
    assert mass == pytest.approx(1.0)
    assert averages == pytest.approx({"m": m, "w": w, "d": m * m, "t": pi + (1 - pi) * r ** 3})


@pytest.mark.parametrize("method", ["wedge", "triangle"])
def test_all_four_node_graphs_legalize_and_match_observed_edge_density(method):
    for bits in product((0, 1), repeat=6):
        graph = Graph(4, {e for e, bit in zip(all_pairs(4), bits) if bit})
        fit = estimate_moments(graph, method)
        assert fit.method_id == ("PE04" if method == "wedge" else "PE05")
        if fit.pi is None:
            assert not fit.diagnostics["converged"]
            continue
        assert 0 <= fit.pi <= 1 and 0 <= fit.rho <= 1
        assert 1 - (1 - fit.rho) * (1 - fit.pi) ** 2 == pytest.approx(len(graph.edges) / 6)
        assert fit.kappa3 == pytest.approx(3 * fit.pi)


def test_negative_wedge_and_upper_clipping_are_exposed():
    negative = estimate_moments(Graph(4, {(0, 1), (2, 3)}))
    assert negative.pi == 0
    assert negative.diagnostics["raw_pi"] == pytest.approx(-1)
    assert negative.diagnostics["negative_raw_pi"]
    assert negative.diagnostics["lower_clipped"]
    star = estimate_moments(Graph(4, {(0, 1), (0, 2), (0, 3)}))
    assert star.diagnostics["raw_pi"] == pytest.approx(1)
    assert star.diagnostics["upper_clipped"]
    assert star.rho == pytest.approx(0, abs=1e-14)


def test_triangle_boundary_and_prespecified_strength_cap():
    graph = Graph(5, {(0, 1), (0, 2), (1, 2)})
    fit = estimate_moments(graph, "triangle", {"kappa3_max": 0.01})
    assert fit.kappa3 == pytest.approx(0.01)
    assert fit.diagnostics["upper_clipped"]
    assert fit.diagnostics["raw_moments"]["t"] == pytest.approx(0.1)
    no_triangles = estimate_moments(Graph(4, {(0, 1)}), "triangle")
    assert no_triangles.pi == 0 and no_triangles.diagnostics["lower_clipped"]


@pytest.mark.parametrize("method", ["wedge", "triangle"])
def test_empty_small_and_complete_graphs_are_explicit(method):
    for n in range(5):
        fit = estimate_moments(Graph(n, ()), method)
        assert (fit.rho, fit.pi) == (0, 0)
    two = estimate_moments(Graph(2, {(0, 1)}), method)
    assert (two.rho, two.pi) == (1, 0)
    saturated = estimate_moments(Graph(4, all_pairs(4)), method)
    assert saturated.pi is None
    assert saturated.diagnostics["status"] == "moment_degenerate_complete_graph"
    small = estimate_moments(Graph(3, {(0, 1)}), method)
    assert small.pi == (None if method == "wedge" else 0)


def test_dense_noncomplete_degeneracy_and_public_config_rejection():
    fit = estimate_moments(Graph(4, set(all_pairs(4)) - {(0, 1)}))
    assert fit.pi is None and fit.diagnostics["status"] == "moment_degenerate"
    for config in ({"truth": {}}, {"kappa3_max": -1}, {"denominator_tol": float("nan")}):
        with pytest.raises(ValueError):
            estimate_moments(Graph(4, ()), public_config=config)


def test_sparse_inversion_retains_tiny_probabilities():
    fit = estimate_moments(Graph(10000, {(0, 1), (0, 2), (1, 2)}), "triangle")
    m = 3 / math.comb(10000, 2)
    recovered = -math.expm1(math.log1p(-fit.rho) + 9998 * math.log1p(-fit.pi))
    assert fit.pi > 0
    assert recovered == pytest.approx(m, rel=1e-12)
