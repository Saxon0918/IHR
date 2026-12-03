import numpy as np
import pytest

import ihr.stage4_s2_solver as solver
from ihr.stage4_s2_population import MOMENT_NAMES, MOMENT_SETS, SCALES


J9 = np.array([[1., .2, .3], [3., 2., .1], [.1, .4, 2.], [2., 5., 1.],
               [.05, .2, -.1], [.1, .05, -.1], [.1, .3, .4], [.2, .1, .8], [.1, .3, 1.]])
OFFSET = np.array([7., 30., 1., 100., .5, .2, 1., 1., 1.])


def affine_population(n, theta, moment_set, Q=64, jacobian=True):
    ix = list(MOMENT_SETS[moment_set])
    return {"values": (OFFSET + J9 @ theta)[ix], "jacobian": J9[ix].copy(), "scales": SCALES[ix]}


def _config(**changes):
    return {"time_limit": 10., "max_population_calls": 300, **changes}


def test_budget_exact_cache_shares_fun_jac_and_all9_subsets():
    budget = solver.PopulationBudget(20, _config(max_population_calls=5), population_callback=affine_population)
    theta = np.array([0., .3, .4])
    all9 = budget.evaluate(theta, "ALL9", 64)
    selected = budget.evaluate(theta, "EXT3-C10", 64)
    assert selected["values"] == pytest.approx(all9["values"][[0, 4, 7]])
    assert selected["moment_names"] == [MOMENT_NAMES[k] for k in [0, 4, 7]]
    assert len(all9["moment_names"]) == 9
    assert budget.population_calls == 1 and budget.cache_hits == 1
    selected["values"][:] = -999
    assert np.all(budget.evaluate(theta, "EXT3-C10", 64)["values"] != -999)
    for k in [1., 2., 3.]:
        budget.evaluate([k, .3, .4], "EXT3-C10", 64)
    with pytest.raises(solver.BudgetExhausted, match="search population-call"):
        budget.evaluate([4., .3, .4], "EXT3-C10", 64)
    budget.evaluate(theta, "EXT3-C10", 128, phase="audit")
    assert budget.population_calls == 5
    with pytest.raises(solver.BudgetExhausted, match="audit population-call"):
        budget.evaluate([.1, .3, .4], "EXT3-C10", 128, phase="audit")


def test_public_grid_has_fixed_nontruth_axes_exact_cache_and_copy_safety(monkeypatch):
    calls = []
    def counted(*args, **kwargs):
        calls.append(1)
        return affine_population(*args, **kwargs)
    monkeypatch.setattr(solver, "population_selected_moments", counted)
    solver._START_GRID_CACHE.clear()
    rows = solver.public_start_grid(20, {"coarse_quadrature_order": 8})
    assert {row["public_a"] for row in rows} == {1., 4., 8.}
    assert {row["theta"][1] for row in rows} == {0., .36, 1.44, 3.24, 6.25}
    assert {row["theta"][2] for row in rows} == {0., .2, .8, 1.6, 3.2, 4.}
    count = len(calls)
    rows[0]["values"][:] = -999
    cached = solver.public_start_grid(20, {"coarse_quadrature_order": 8})
    assert len(calls) == count and np.all(cached[0]["values"] != -999)


@pytest.mark.parametrize("moment_set", ["RE3", "RE4", "EXT3-C10", "EXT5-C10"])
def test_full_affine_fit_face_profiles_audit_and_independent_kkt(moment_set):
    theta = np.array([.4, .7, .8])
    observed = affine_population(20, theta, moment_set)["values"]
    out = solver.solve_box_minimum_distance(20, observed, moment_set, public_config=_config(),
                                           start_grid=[], population_callback=affine_population)
    assert out["legal_output"], out
    assert out["theta"] == pytest.approx(theta, abs=3e-4)
    assert out["quadrature_audit"]["complete"]
    assert out["kkt"]["status"] == "ok"
    assert any(row["source"] == "joint_v_b_lower_face" for row in out["candidates"])
    assert len(out["profile_fixed_b"]) == 6
    assert not out["global_certified"]
    assert not out["near_optimal"]["is_confidence_interval"]
    assert not out["near_optimal"]["continuous_hull_is_feasible"]
    assert out["resources"]["population_calls"] <= 300


def test_fixed_coordinate_oracle_kkt_keeps_full_gradient_and_masks_only_fixed_direction():
    observed = affine_population(20, [.4, .7, 2.], "EXT5-C10")["values"]
    out = solver.solve_box_minimum_distance(20, observed, "EXT5-C10", public_config=_config(),
        fixed_coordinates={"b": 1.}, start_grid=[], population_callback=affine_population)
    assert out["legal_output"] and out["theta"][2] == 1.
    assert out["kkt"]["status"] == "ok"
    assert abs(out["kkt"]["gradient_full"][2]) > 1e-4
    assert out["kkt"]["gradient"][2] == 0.
    assert out["kkt"]["conditional_on_fixed_coordinates"]
    assert out["information_regime"] == "oracle_diagnostic"


def test_boundary_signs_are_checked_independently_of_optimizer_success():
    # The unconstrained affine answer has negative v/b, so the finite-box
    # optimum lies on a boundary; a correct positive boundary gradient passes.
    observed = affine_population(20, [.2, -.4, -.5], "EXT5-C10")["values"]
    out = solver.solve_box_minimum_distance(20, observed, "EXT5-C10", start_grid=[],
        public_config=_config(), population_callback=affine_population)
    assert out["legal_output"] and out["kkt"]["status"] == "ok"
    assert np.any(out["boundary"]["lower"])
    active = out["boundary"]["lower"]
    assert np.min(out["kkt"]["gradient_full"][active]) >= -1e-6


def test_quadrature_discrepancy_triggers_audit_order_polish():
    def shifted(n, theta, moment_set, Q=64, jacobian=True):
        out = affine_population(n, theta, moment_set, Q, jacobian)
        if Q < 128:
            out["values"] = out["values"] + .02
        return out
    theta = np.array([.4, .7, .8])
    observed = affine_population(20, theta, "EXT5-C10")["values"]
    out = solver.solve_box_minimum_distance(20, observed, "EXT5-C10", start_grid=[],
        public_config=_config(), population_callback=shifted)
    assert out["quadrature_audit"]["polish_triggered"]
    assert any(row["source"] == "Q_audit_polish" for row in out["candidates"])
    assert out["theta"] == pytest.approx(theta, abs=3e-4)
    assert out["kkt"]["status"] == "ok"


def test_budget_stop_preserves_best_and_reserved_audit_result():
    observed = affine_population(20, [.4, .7, .8], "EXT5-C10")["values"]
    out = solver.solve_box_minimum_distance(20, observed, "EXT5-C10", start_grid=[],
        public_config=_config(max_population_calls=18), population_callback=affine_population)
    assert out["theta"] is not None and out["candidates"]
    assert out["legal_output"] and out["resources"]["population_calls"] <= 18
    assert out["resources"]["search_exhausted"]
    assert out["status"] != "no_legal_candidate"


def test_explicit_multiple_exact_candidates_retained_and_tie_rule_is_public():
    def multiroot(n, theta, moment_set, Q=64, jacobian=True):
        c, v, b = theta
        values = np.zeros(9)
        jac = np.zeros((9, 3))
        values[[0, 4, 7]] = [c, (v - 1.) ** 2, (b - .8) ** 2]
        jac[[0, 4, 7]] = [[1., 0., 0.], [0., 2 * (v - 1.), 0.], [0., 0., 2 * (b - .8)]]
        ix = list(MOMENT_SETS[moment_set])
        return {"values": values[ix], "jacobian": jac[ix]}
    roots = [[0., v, b] for v in [.5, 1.5] for b in [.5, 1.1]]
    out = solver.solve_box_minimum_distance(20, [0., .25, .09], "EXT3-C10", starts=roots,
        start_grid=[], public_config=_config(), population_callback=multiroot)
    assert out["legal_output"]
    assert len([row for row in out["candidates"] if row["source"] == "explicit_start"]) == 4
    assert out["theta"] == pytest.approx([0., .5, .5], abs=1e-6)
    assert len(out["initializations"]) == 6


def test_config_truth_and_unsupported_closure_are_explicit():
    with pytest.raises(ValueError, match="truth/Oracle"):
        solver.solve_box_minimum_distance(20, [1., .4, .2], "EXT3-C10", public_config={"true_b": 1.})
    out = solver.solve_box_minimum_distance(20, [1., .4, .2], "EXT3-C10",
                                           public_config={"include_zero_background": True}, start_grid=[])
    assert out["status"] == "unsupported_zero_background_closure" and not out["legal_output"]


def test_real_population_ext3_profile_full_fit_and_q128_audit_share_budget():
    from ihr.stage4_s2_population import population_selected_moments
    theta = np.array([0., .4, .3])
    observed = population_selected_moments(20, theta, "EXT3-C10", Q=64)["values"]
    out = solver.solve_ext3_profile(20, observed,
        {"time_limit": 15., "max_population_calls": 180}, start_grid=[])
    assert out["legal_output"] and out["theta"] == pytest.approx(theta, abs=1e-5)
    assert out["kkt"]["status"] == "ok" and out["quadrature_audit"]["complete"]
    assert out["resources"]["population_calls"] <= 180
    assert out["exact_profile"]["cost"]["population_calls"] <= out["resources"]["population_calls"]
    assert out["resources"]["calls_by_quadrature_order"][128] >= 1
    assert not out["global_certified"]


def _small_discrepancy_double_well(delta=1e-7):
    """Two almost tied minima whose order changes with tiny integration error.

    All changes are below the standalone moment/gradient audit thresholds.
    Both v and b are fixed in the numerical tests, leaving a transparent
    independent one-dimensional objective in c.
    """
    def callback(n, theta, moment_set, Q=64, jacobian=True):
        c, v, b = theta
        sign = 1. if Q < 128 else -1.
        values = np.zeros(9)
        jac = np.zeros((9, 3))
        values[0] = 7 * (.001 + sign * delta * c)
        jac[0, 0] = 7 * sign * delta
        values[1] = 70 * .001 * (c * c - 1.)
        jac[1, 0] = 70 * .002 * c
        ix = list(MOMENT_SETS[moment_set])
        return {"values": values[ix], "jacobian": jac[ix]}
    return callback


def _ranking_fit(callback, budget=None):
    return solver.solve_box_minimum_distance(20, np.zeros(4), "RE4", starts=[[-1., 1., .5], [1., 1., .5]],
        start_grid=[], fixed_coordinates={"v": 1., "b": .5}, public_config=_config(),
        population_callback=callback if budget is None else None, budget=budget)


def test_material_q128_ranking_reversal_triggers_polish_below_pointwise_thresholds():
    out = _ranking_fit(_small_discrepancy_double_well())
    audit = out["quadrature_audit"]
    assert audit["objective_ranking_changed"] and audit["material_objective_ranking_changed"]
    assert audit["ranking_winner_improvement_at_audit_order"] > audit["ranking_tie_tolerance"]
    assert audit["ranking_reversals"]
    assert all(row["scaled_moment_delta_inf"] < audit["scaled_moment_tolerance"] for row in audit["rows"])
    assert all(row["scaled_gradient_delta_inf"] < audit["gradient_tolerance"] for row in audit["rows"])
    assert audit["polish_triggered"] and audit["polish_attempted"] and audit["polish_completed"]
    assert audit["complete"] and not audit["polish_required_but_unresolved"]
    assert any(row["source"] == "Q_audit_polish" for row in out["candidates"])


def test_numerically_equivalent_q128_tie_jitter_does_not_trigger_ranking_polish():
    out = _ranking_fit(_small_discrepancy_double_well(delta=1e-12))
    audit = out["quadrature_audit"]
    assert not audit["material_objective_ranking_changed"]
    assert not audit["ranking_reversals"] and not audit["polish_triggered"]
    assert audit["complete"] and audit["polish_status"] == "not_required"


def test_ranking_polish_budget_exhaustion_remains_an_incomplete_audit(monkeypatch):
    callback = _small_discrepancy_double_well()
    budget = solver.PopulationBudget(20, _config(), population_callback=callback)
    original = solver.least_squares
    def limited(*args, **kwargs):
        if budget.phase == "audit":
            raise solver.BudgetExhausted("reserved Qa solve budget exhausted")
        return original(*args, **kwargs)
    monkeypatch.setattr(solver, "least_squares", limited)
    out = _ranking_fit(callback, budget)
    audit = out["quadrature_audit"]
    assert audit["reevaluation_complete"] and audit["material_objective_ranking_changed"]
    assert audit["polish_triggered"] and not audit["polish_completed"]
    assert audit["polish_required_but_unresolved"] and not audit["complete"]
    assert audit["polish_status"] == "unresolved_budget_exhausted"
    assert out["status"] != "ok" and out["legal_output"]
