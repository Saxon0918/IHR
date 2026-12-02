"""Independent D0 likelihood identities, zero scores and retained fit records."""
from itertools import product
import math

import numpy as np
import pytest
from scipy.special import expit

import ihr.composite_likelihood as legacy
from ihr.data import Graph, Hypergraph, all_pairs
from ihr.stage3_diagnostics import (
    composite_decomposition, profile_composite, zero_score_diagnostics,
)


@pytest.mark.parametrize("b", [0., .03, .4, 2.9])
def test_equations3_and5_against_every_n4_graph_and_direct_old_objective(b):
    rho = dict(zip(all_pairs(4), [.05, .13, .45, .25, .31, .77]))
    u = [-.3, .1, -.2, .4]
    for bits in product((0, 1), repeat=6):
        graph = Graph(4, {pair for pair, bit in zip(all_pairs(4), bits) if bit})
        result = composite_decomposition(graph, rho, b, u=u, lambda_u=1.7, omega=.6)
        direct = legacy.triad_composite_loglik_direct(graph, rho, b / 3)
        pair_logits = np.array([math.log(rho[pair] / (1 - rho[pair])) for pair in all_pairs(4)])
        edge = legacy.edge_composite_value_gradient(graph, pair_logits, b)[0]
        penalty = 1.7 * sum(x*x for x in u) / 2
        assert result["L_T"] == pytest.approx(direct, abs=1e-11)
        assert result["L_E"] == pytest.approx(edge, abs=1e-11)
        assert result["L_dep"] == pytest.approx(direct - 2 * edge, abs=1e-11)
        assert result["objective"] == pytest.approx(.4 * edge + .6 * direct / 2 - penalty, abs=1e-11)
        assert result["objective_rewritten"] == pytest.approx(result["objective"], abs=1e-11)
        assert result["regularization"] == pytest.approx(penalty)
        assert result["equation5_domain_valid"]


@pytest.mark.parametrize("omega", [0., .4, 1.])
def test_equation4_fixed_background_matches_old_gradient_and_right_difference(omega):
    rho = dict(zip(all_pairs(4), [.09, .13, .45, .25, .31, .77]))
    for bits in product((0, 1), repeat=6):
        graph = Graph(4, {pair for pair, bit in zip(all_pairs(4), bits) if bit})
        result = zero_score_diagnostics(graph, rho, u=[-.3, .1, -.2, .4],
                                        lambda_u=1.7, omega=omega)
        assert result["status"] == "ok"
        assert max(result["analytic_absolute_errors"].values()) < 1e-10
        assert result["penalty_does_not_depend_on_kappa3"]
        assert not result["global_optimum_certified"]
        assert not result["profile_envelope_conditions_verified"]
        for label in ("S_E", "S_D", "total"):
            assert min(fd["derivatives"][label]["scaled_absolute_error"] for fd in result["finite_differences"]) < 1e-6


def test_n3_zero_score_and_no_triangle_aggregations():
    graph = Graph(3, {(0, 1), (0, 2), (1, 2)})
    rho = .2
    result = zero_score_diagnostics(graph, rho)
    # With n=3 one event forces all three edges; d_b log(P111)|0 = 1/rho^3-1.
    assert result["analytic"]["total"] == pytest.approx(1 / rho**3 - 1)
    empty = Graph(4, set())
    result = zero_score_diagnostics(empty, rho)
    assert result["analytic"]["raw_sum_D"] == pytest.approx(2 * math.comb(4, 3))


def test_exact_background_boundaries_do_not_get_clipped():
    empty = composite_decomposition(Graph(4, set()), 0., 0.)
    assert empty["objective"] == 0 and empty["L_dep"] == 0
    assert empty["status"] == "ok"
    complete = composite_decomposition(Graph(4, all_pairs(4)), 1., 3.)
    assert complete["objective"] == 0 and complete["L_dep"] == 0
    impossible = composite_decomposition(Graph(4, {(0, 1)}), 0., 0.)
    assert impossible["objective"] == -math.inf
    assert impossible["L_dep"] is None
    assert impossible["status"] == "zero_probability_observation"
    assert zero_score_diagnostics(Graph(4, set()), 0.)["status"] == "not_applicable_probability_boundary"


def test_logits_preserve_saturated_background_survival():
    graph = Graph(4, {(0, 1), (0, 2), (1, 2)})
    eta = np.array([60., -60., 60., 25., -40., 50.])
    rho = dict(zip(all_pairs(4), expit(eta)))
    result = composite_decomposition(graph, rho, .8, pair_logits=eta)
    assert math.isfinite(result["objective"])
    assert result["identity_absolute_error"] < 1e-10
    assert result["L_E"] < -100  # actual absent-edge survival, never a 1-rho roundoff.


def test_profile_refits_each_grid_point_and_preserves_all_three_starts():
    graph = Graph(7, {(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (4, 5)})
    config = {"profile_grid": [0., .5, 1.], "max_iterations": 80,
              "profile_point_time_limit": 8., "lambda_u": 1.}
    result = profile_composite(graph, config, np.random.default_rng(7103))
    assert result["information_regime"] == "graph_only" and not result["oracle_access"]
    assert result["grid"] == [0., .5, 1.]
    assert not result["global_optimum_certified"]
    for point in result["points"]:
        assert len(point["initializations"]) == 3
        assert point["initializations_planned"] == 3
        assert point["initializations_attempted"] == 3
        assert point["objective"] == max(row["objective_value"] for row in point["initializations"])
        for row in point["initializations"]:
            assert row["learn_kappa3"] is False
            assert row["final_kappa3"] == point["kappa3"]
            assert len(row["gradient"]) == graph.n + 1
            assert row["decomposition"]["objective"] == pytest.approx(row["objective_value"], abs=1e-10)
            assert row["decomposition"]["identity_absolute_error"] < 1e-10
            assert row["projected_gradient_norm"] >= 0
    score = result["points"][0]["zero_scores"]
    assert score["old_problem_gradient_absolute_error"] < 1e-10


def test_uniform_profile_and_rng_reproducibility():
    graph = Graph(5, {(0, 1), (0, 2), (1, 2), (3, 4)})
    config = {"model": "uniform", "profile_grid": [0., .5],
              "profile_point_time_limit": 5., "max_iterations": 80}
    first = profile_composite(graph, config, np.random.default_rng(92))
    second = profile_composite(graph, config, np.random.default_rng(92))
    for a, b in zip(first["points"], second["points"]):
        assert a["objective"] == pytest.approx(b["objective"], abs=1e-12)
        assert [x["seed"] for x in a["initializations"]] == [x["seed"] for x in b["initializations"]]
        assert [x["initial_theta"] for x in a["initializations"]] == [x["initial_theta"] for x in b["initializations"]]


def test_profile_budget_keeps_not_run_records():
    graph = Graph(7, {(0, 1), (0, 2), (1, 2), (2, 3)})
    result = profile_composite(graph, {"profile_grid": [0., .5],
        "profile_time_limit": .01, "profile_point_time_limit": 1e-12}, np.random.default_rng(17))
    assert len(result["points"]) == 2
    assert all(len(p["initializations"]) == 3 for p in result["points"])
    assert all(row["status"] == "not_run_time_limit" for p in result["points"] for row in p["initializations"])
    assert result["status"] == "fit_warning"


def test_diagnostics_public_inputs_and_domains():
    graph = Graph(5, {(0, 1)})
    with pytest.raises(TypeError, match="Graph"):
        composite_decomposition(Hypergraph(5, {(0, 1, 2)}), .1, 1.)
    with pytest.raises(ValueError, match="Latent truth"):
        profile_composite(graph, {"true_kappa3": 1}, np.random.default_rng(1))
    with pytest.raises(ValueError, match="three"):
        profile_composite(graph, {"profile_starts": 2}, np.random.default_rng(1))
    with pytest.raises(ValueError, match="legal domain"):
        profile_composite(graph, {"omega": 2}, np.random.default_rng(1))
    with pytest.raises(ValueError, match="FD step"):
        zero_score_diagnostics(graph, .1, finite_difference_steps=[0.])
    with pytest.raises(ValueError, match="kappa3"):
        composite_decomposition(graph, .1, 7.)
