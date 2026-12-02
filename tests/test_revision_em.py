from itertools import combinations
import json

import numpy as np
import pytest

from ihr.data import Graph
from ihr.revision_em import fit_exact_em, exact_em_compare


def triangle_tail():
    return Graph(4, ((0, 1), (0, 2), (1, 2), (2, 3)))


@pytest.mark.parametrize("model", ["uniform", "degree"])
@pytest.mark.parametrize("fixed", [0., .05])
def test_exact_em_fixed_pi_has_matched_monotone_observed_objective(model, fixed):
    graph = triangle_tail()
    result = fit_exact_em(graph, {"model": model, "outer_iterations": 8, "lambda_u": 1., "component_limit": 4},
                          np.random.default_rng(1), initial={"alpha": -2., "pi": fixed}, known_pi=fixed)
    assert result.pi == fixed
    assert result.information_regime == "known_pi_oracle"
    assert result.diagnostics["status"] in ("ok", "fit_warning")
    assert np.all(np.diff([v["observed_objective"] for v in result.diagnostics["trace"]]) >= -1e-8)
    assert len(result.rho) == 6
    assert abs(np.mean(result.parameters["u"])) < 1e-12
    for entry in result.diagnostics["trace"][1:]:
        assert entry["preceding_mstep"]["q_change_same_estep"] >= -1e-8


def test_unknown_pi_null_model_is_not_a_positive_floor():
    graph = Graph(5, ((0, 1), (1, 2), (2, 3), (3, 4)))
    result = fit_exact_em(graph, {"model": "uniform", "outer_iterations": 5}, np.random.default_rng(3))
    assert result.pi == 0.
    assert result.diagnostics["pi_boundary_zero"]
    assert any(v["pi"] == 0 for v in result.diagnostics["initializations"])
    assert result.diagnostics["initialization_selection"].startswith("best_found")
    assert not result.diagnostics["global_optimum_certified"]


def test_exact_component_preflight_refuses_exponential_budget_without_estimate():
    graph = Graph(5, combinations(range(5), 2))
    result = fit_exact_em(graph, {"component_limit": 4}, np.random.default_rng(0))
    assert result.diagnostics["status"] == "resource_skipped"
    assert result.diagnostics["max_component"] == 10
    assert result.pi is None and result.rho == {}
    comparison = exact_em_compare(graph, {"component_limit": 4}, np.random.default_rng(0))
    assert comparison["status"] == "resource_skipped"
    assert comparison["exact_estimate"] is None


def test_matched_mcem_uses_same_actual_initial_state_and_penalty():
    result = exact_em_compare(triangle_tail(), {"model": "degree", "outer_iterations": 3, "run_profile": False,
        "lambda_u": 2., "mcem_inference": {"chains": 2, "burn_in": 10, "samples": 30, "gibbs_backend": "python"}},
        np.random.default_rng(5), initial={"alpha": -1., "u": [.2, -.2, .1, -.1], "pi": .03})
    assert result["status"] == "completed"
    assert result["same_initialization"] and result["same_penalty"]
    exact, mc = result["exact_estimate"], result["mcem_estimate"]
    assert exact["diagnostics"]["initial_theta"] == mc["diagnostics"]["initial_theta"]
    assert exact["diagnostics"]["initial_pi"] == mc["diagnostics"]["initial_pi"] == .03
    assert any(v["e_step_kind"] == "component_exact_gibbs" for v in mc["diagnostics"]["trace"])
    assert all(v["pi_update_full_universe"] == 4 for v in [e["preceding_mstep"] for e in exact["diagnostics"]["trace"][1:]])
    json.dumps(result, allow_nan=False)


def test_uniform_profile_reports_best_found_without_global_certificate():
    result = exact_em_compare(triangle_tail(), {"outer_iterations": 2, "profile_alphas": [-2.],
        "profile_kappas": [.1], "profile_maxiter": 3,
        "mcem_inference": {"chains": 1, "burn_in": 2, "samples": 5, "gibbs_backend": "python"}}, np.random.default_rng(5))
    profile = result["uniform_profile"]
    assert profile["best_found"] is not None
    assert profile["objective_evaluations"] > 0
    assert profile["global_optimum_certified"] is False


@pytest.mark.parametrize("config", [{"lambda_u": np.nan}, {"pi_beta": (.5, 1.)}, {"component_limit": 21},
                                    {"kappa3_max": np.inf}, {"model": "degree_block"}, {"outer_iterations": 0}])
def test_invalid_numeric_or_undeclared_model_inputs_are_rejected(config):
    with pytest.raises(ValueError):
        fit_exact_em(triangle_tail(), config, np.random.default_rng(0))


def test_invalid_initial_state_is_rejected_and_no_truth_is_consumed():
    with pytest.raises(ValueError):
        fit_exact_em(triangle_tail(), {}, np.random.default_rng(0), initial={"theta": [np.nan]})
    graph = triangle_tail()
    cfg = {"outer_iterations": 3, "fixed_pi": .02}
    first = fit_exact_em(graph, cfg, np.random.default_rng(33), initial={"alpha": -2.})
    # An alternative labeling exists only on the evaluation side.
    alternative_truth = set(graph.edges)
    assert alternative_truth
    second = fit_exact_em(graph, cfg, np.random.default_rng(33), initial={"alpha": -2.})
    assert first.pi == second.pi and first.rho == second.rho


def test_degree_initial_state_applies_declared_centered_gauge():
    result = exact_em_compare(triangle_tail(), {"model": "degree", "outer_iterations": 1, "run_profile": False,
        "mcem_inference": {"chains": 1, "burn_in": 2, "samples": 5, "gibbs_backend": "python"}},
        np.random.default_rng(2), initial={"alpha": -2., "u": [1., 2., 3., 4.], "pi": .05})
    assert np.mean(result["shared_initialization"]["theta"][1:]) == pytest.approx(0.)
