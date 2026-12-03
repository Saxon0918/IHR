from math import comb, exp, log, sqrt
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import root
from scipy.special import expit

from ihr.stage4_s2_geometry import (background_missing_probability,
    solve_alpha_given_projected_mean, absence_feasibility_bounds,
    uniform_two_moment_inverse, two_absence_inequalities,
    true_weighted_triangle_response, eliminated_jacobian,
    profile_ext3_exact_roots)


def _independent_s(alpha, v):
    if not v:
        return expit(-alpha)
    return quad(lambda z: expit(-alpha - sqrt(2 * v) * z) * exp(-z * z / 2) / sqrt(2 * np.pi),
                -12., 12., epsabs=1e-13, epsrel=1e-13)[0]


@pytest.mark.parametrize("v,b", [(0., 0.), (0., 1.), (.25, .4), (2.25, 2.)])
def test_monotone_mean_root_matches_independent_adaptive_integral(v, b):
    n, alpha = 40, -2.7
    q = 1 - b / comb(n - 1, 2)
    mu = (n - 1) * (1 - _independent_s(alpha, v) * q ** (n - 2))
    out = solve_alpha_given_projected_mean(n, mu, v, b, quadrature_order=128)
    assert out["status"] == "ok"
    assert out["alpha"] == pytest.approx(alpha, abs=2e-10)
    assert abs(out["mean_residual"]) < 1e-10
    h = 1e-6
    high = solve_alpha_given_projected_mean(n, mu, v + h, b, quadrature_order=128)
    low = solve_alpha_given_projected_mean(n, mu, max(0., v - h), b, quadrature_order=128)
    difference = (high["alpha"] - low["alpha"]) / (h if v == 0 else 2 * h)
    assert difference == pytest.approx(out["alpha_v_at_fixed_mu"], abs=2e-6)


def test_mean_degeneracy_closure_qzero_and_finite_box_are_explicit():
    assert solve_alpha_given_projected_mean(3, 2., 0., 1.)["status"] == "saturated_projection_unidentified"
    assert solve_alpha_given_projected_mean(3, 1., 0., 1.)["status"] == "infeasible_mean"
    assert solve_alpha_given_projected_mean(20, 19., 0., 0.)["status"] == "complete_graph_background_limit"
    closure = solve_alpha_given_projected_mean(20, 0., 1., 0., allow_closure=True)
    assert closure["status"] == "zero_background_closure" and not closure["v_identified"]
    assert solve_alpha_given_projected_mean(20, 0., 0., 1.)["status"] == "infeasible_mean"
    assert solve_alpha_given_projected_mean(20, -1., 0., 0.)["status"] == "invalid_projected_mean"
    alpha, n = -3., 20
    mu = (n - 1) * expit(alpha)
    out = solve_alpha_given_projected_mean(n, mu, 0., 0., {"c": [-8., -7.]})
    assert out["status"] == "alpha_outside_box" and out["outside_direction"] == "above"
    assert out["theta"] is None


@pytest.mark.parametrize("alpha", [-9., -7., -5., -.8])
def test_strong_variance_background_rule_and_derivatives_match_independent_quad(alpha):
    v, n, b = 6.25, 300, 1.
    phi = lambda z: exp(-z * z / 2) / sqrt(2 * np.pi)
    eta = lambda z: alpha + sqrt(2 * v) * z
    prime = lambda z: expit(eta(z)) * expit(-eta(z))
    reference = np.array([
        _independent_s(alpha, v),
        -quad(lambda z: prime(z) * phi(z), -12., 12., epsabs=1e-13, epsrel=1e-13)[0],
        -quad(lambda z: prime(z) * (1 - 2 * expit(eta(z))) * phi(z), -12., 12., epsabs=1e-13, epsrel=1e-13)[0]])
    out = background_missing_probability(alpha, v, 128)
    actual = np.array([out["s"], out["s_alpha"], out["s_v"]])
    # Use the frozen finite-moment and derivative tolerances separately;
    # derivative validation is not assigned the finite-moment threshold.
    assert abs(actual[0] - reference[0]) * (n - 1) / 7 < 1e-10
    assert np.max(np.abs(actual[1:] - reference[1:])) * (n - 1) / 7 < 1e-6
    assert out["background_requested_Q"] == 128 and out["background_effective_Q"] == 256
    q = 1 - b / comb(n - 1, 2)
    mu = (n - 1) * (1 - reference[0] * q ** (n - 2))
    inverse = solve_alpha_given_projected_mean(n, mu, v, b, quadrature_order=128)
    assert inverse["status"] == "ok" and inverse["alpha"] == pytest.approx(alpha, abs=2e-10)
    assert inverse["background_effective_Q"] == 256 and not inverse["absence_Q2_rule_changed"]


def test_background_q512_is_stable_and_mean_root_matches_population_convention():
    from ihr.stage4_s2_population import background_mean
    n, alpha, v, b = 300, -7., 6.25, 1.
    c = alpha + log(n - 1)
    for requested in (32, 64, 128, 256, 512):
        out = background_missing_probability(alpha, v, requested)
        assert out["background_effective_Q"] == min(512, 2 * requested)
        assert 0 < out["background_actual_nodes"] <= out["background_effective_Q"]
        assert np.isfinite([out["s"], out["s_alpha"], out["s_v"]]).all()
        assert (n - 1) * (1 - out["s"]) == pytest.approx(background_mean(n, c, v, Q=requested), abs=1e-12)
    requested = 64
    a = background_mean(n, c, v, Q=requested)
    q = 1 - b / comb(n - 1, 2)
    mu = (n - 1) * (1 - (1 - a / (n - 1)) * q ** (n - 2))
    inverse = solve_alpha_given_projected_mean(n, mu, v, b, quadrature_order=requested)
    assert inverse["alpha"] == pytest.approx(alpha, abs=2e-10)


def test_background_rule_upgrade_does_not_change_absence_q_squared_rule():
    from ihr.stage4_s2_geometry import _absence_at_mean_root
    from ihr.stage4_bounded_moments import population_absence_moments
    n, v, b, Q, m = 30, 6.25, .3, 16, 3
    s = background_missing_probability(-6., v, Q)["s"]
    q = 1 - b / comb(n - 1, 2)
    mu = (n - 1) * (1 - s * q ** (n - 2))
    inverse = solve_alpha_given_projected_mean(n, mu, v, b, quadrature_order=Q)
    actual = _absence_at_mean_root(n, inverse, m, Q)
    reference = population_absence_moments(n, inverse["alpha"], sqrt(v), b, [m], Q)["values"][0]
    assert actual == pytest.approx(reference, abs=1e-12)


@pytest.mark.parametrize("b", [0., 1e-6, .3, 2.])
def test_uniform_analytic_inverse_and_jensen_equality(b):
    n, m, alpha = 100, 10, -4.
    K, s = comb(n - 1, 2), expit(-alpha)
    q = 1 - b / K
    u = s * q ** (n - 2)
    A = s ** m * q ** (m * (n - 2) - comb(m, 2))
    out = uniform_two_moment_inverse(n, (n - 1) * (1 - u), A, m)
    assert out["status"] == "ok"
    assert out["alpha"] == pytest.approx(alpha, abs=1e-10)
    assert out["b"] == pytest.approx(b, abs=2e-11)
    check = absence_feasibility_bounds(n, (n - 1) * (1 - u), {m: A})
    assert check["status"] == "ok" and check["b_upper"] == pytest.approx(b, abs=2e-11)


def test_uniform_inverse_illegal_and_redundant_moments_not_clipped():
    n, u = 20, .7
    mu = (n - 1) * (1 - u)
    assert uniform_two_moment_inverse(n, mu, .4, 2)["status"] == "infeasible"
    assert uniform_two_moment_inverse(n, mu, u, 1)["status"] == "redundant_absence_moment"
    assert uniform_two_moment_inverse(n, mu, 1., 0)["status"] == "redundant_absence_moment"
    assert uniform_two_moment_inverse(n, mu, .2, 1)["status"] == "infeasible"


def test_necessary_bounds_for_nonconstant_discrete_y_and_two_absences():
    n, b = 30, .4
    K, N = comb(n - 1, 2), n - 2
    q = 1 - b / K
    y, w = np.array([.2, .8]), np.array([.4, .6])
    s = w @ y
    u = s * q ** N
    moments = {m: q ** (m * N - comb(m, 2)) * (w @ y ** m) for m in [0, 1, 2, 5, 10]}
    out = absence_feasibility_bounds(n, (n - 1) * (1 - u), moments)
    assert out["status"] == "ok" and out["b_upper"] >= b - 1e-10
    assert out["redundant_m"] == [0, 1]
    pair = two_absence_inequalities(n, 2, 5, moments[2], moments[5], b)
    assert pair["satisfied"] and pair["lower_log_slack"] > 0
    with pytest.raises(ValueError, match="1 <= m1"):
        two_absence_inequalities(n, 0, 2, 1., moments[2], b)
    impossible = absence_feasibility_bounds(n, (n - 1) * (1 - u), {2: u ** 2 / 2})
    assert impossible["status"] == "infeasible"
    assert absence_feasibility_bounds(n, (n - 1) * (1 - u), {2: 0.})["status"] == "infeasible"
    assert absence_feasibility_bounds(n, 0., {0: 1., 2: 1.})["status"] == "degenerate_mean"
    assert absence_feasibility_bounds(n, n - 1., {0: 1., 2: 0.})["status"] == "degenerate_mean"


def test_true_c_peak_matches_old_independent_integral_and_finite_difference():
    from ihr.stage4_weighted_triangles import population_weighted_triangle_moment
    n, m, alpha, tau = 20, 2, -2.4, .6
    base = population_weighted_triangle_moment(n, alpha, tau, 0., m, quadrature_order=12)
    H = base["true_retention_coefficient"]
    peak = true_weighted_triangle_response(n, m, .3, H)["peak_b"]
    for b in [.3, peak, 4.]:
        out = true_weighted_triangle_response(n, m, b, H)
        ref = population_weighted_triangle_moment(n, alpha, tau, b, m, quadrature_order=12)
        assert out["true_mass"] == pytest.approx(ref["true"], abs=1e-12)
        h = 1e-5
        derivative = (population_weighted_triangle_moment(n, alpha, tau, b + h, m, quadrature_order=12)["true"] -
                      population_weighted_triangle_moment(n, alpha, tau, b - h, m, quadrature_order=12)["true"]) / (2 * h)
        assert out["derivative"] == pytest.approx(derivative, abs=1e-9)
    assert abs(true_weighted_triangle_response(n, m, peak, H)["derivative"]) < 1e-12
    assert true_weighted_triangle_response(3, 0, .4)["derivative"] == 1.
    assert true_weighted_triangle_response(3, 0, .4)["peak_b"] is None


def test_schur_profile_derivative_with_independent_implicit_numeric_root():
    c, v, b = .2, .4, .6
    def g(x):
        c, v, b = x
        return np.array([c + 2 * v + 3 * b, c * c + v + 2 * b, np.exp(c) + v * v + b ** 3])
    j = np.array([[1., 2., 3.], [2 * c, 1., 2.], [np.exp(c), 2 * v, 3 * b * b]])
    out = eliminated_jacobian(j)
    assert out["determinant_identity_error"] < 1e-12
    reference = g([c, v, b])
    h = 1e-6
    cs = []
    for new_b in [b - h, b + h]:
        fit = root(lambda cv: g([*cv, new_b])[:2] - reference[:2], [c, v], tol=1e-11)
        assert fit.success
        cs.append(g([*fit.x, new_b])[2])
    assert (cs[1] - cs[0]) / (2 * h) == pytest.approx(out["profile_derivative"], abs=1e-6)
    weak = eliminated_jacobian([[1., 0., 0.], [0., 0., 1.], [0., 1., 0.]])
    assert weak["requires_2d_fallback"] and weak["profile_derivative"] is None


def _toy_population(touch=False):
    def callback(n, theta, moment_set, Q=64, jacobian=True):
        c, v, b = theta
        K, N = comb(n - 1, 2), n - 2
        q = 1 - b / K
        s = background_missing_probability(c - log(n - 1), v, Q)
        mu = (n - 1) * (1 - s["s"] * q ** N)
        jmu = [-(n - 1) * q ** N * s["s_alpha"], -(n - 1) * q ** N * s["s_v"],
                (n - 1) * s["s"] * N * q ** (N - 1) / K]
        if touch:
            a, av = .55 + .01 * (v - 1.2) ** 2, .02 * (v - 1.2)
            cval, cb = 2 + .1 * (b - .4) ** 2, .2 * (b - .4)
        else:
            a, av = .55 + .01 * (v - .5) * (v - 2.), .01 * (2 * v - 2.5)
            cval, cb = 2 + .1 * (b - .3) * (b - .8), .1 * (2 * b - 1.1)
        return {"values": np.array([mu, a, cval]), "jacobian": np.array([jmu, [0., av, 0.], [0., 0., cb]])}
    return callback


def _profile_config():
    return {"n": 20, "parameter_bounds": {"lower": [-8., 0., 0.], "upper": [5., 3., 1.]},
            "Q": 24, "time_limit": 20., "max_population_calls": 5000,
            "profile_use_population_absence": True,
            "profile_b_grid": [0., .5, 1.], "profile_v_grid": [0., .7, 1.5, 2.3, 3.]}


def test_profile_discovers_multiple_v_branches_and_multiple_c_roots_without_global_claim():
    out = profile_ext3_exact_roots([5.7, .55, 2.], _profile_config(), population_callback=_toy_population())
    assert out["status"] == "roots_found", out["diagnostics"]
    assert len(out["roots"]) == 4
    pairs = sorted(((r["v"], r["b"]) for r in out["roots"]), key=lambda pair: (round(pair[0], 5), pair[1]))
    assert np.array(pairs) == pytest.approx(np.array([[.5, .3], [.5, .8], [2., .3], [2., .8]]), abs=2e-6)
    assert len(out["branches"]) == 2
    assert not out["global_certified"] and not out["diagnostics"]["all_roots_found_claim"]
    assert out["cost"]["population_calls"] > 0


def test_profile_searches_even_v_root_and_touching_c_root():
    config = _profile_config()
    config["profile_2d_starts"] = 1
    out = profile_ext3_exact_roots([5.7, .55, 2.], config, population_callback=_toy_population(True))
    assert out["status"] == "roots_found", out["diagnostics"]
    assert any(abs(r["v"] - 1.2) < 1e-4 and abs(r["b"] - .4) < 1e-4 for r in out["roots"])
    assert out["diagnostics"].get("C_stationary_candidates")


def test_profile_reports_impossible_small_n_and_budget_states():
    impossible = profile_ext3_exact_roots([5.7, .2, 2.], _profile_config(), population_callback=_toy_population())
    assert impossible["status"] == "necessary_infeasible" and impossible["cost"]["population_calls"] == 0
    small = profile_ext3_exact_roots([1., .5, .1], {"n": 4})
    assert small["status"] == "rank_deficient_absence_mark"
    limited = profile_ext3_exact_roots([5.7, .55, 2.], _profile_config(),
                                      population_callback=_toy_population(), max_population_calls=2)
    assert limited["status"] == "budget_exhausted" and limited["cost"]["population_calls"] == 2


def test_real_population_profile_recovers_off_grid_parameter_with_shared_callback():
    from ihr.stage4_s2_population import population_selected_moments
    theta = np.array([0., .4, .3])
    observed = population_selected_moments(20, theta, "EXT3-C10", Q=24)["values"]
    calls = []
    def counted(*args, **kwargs):
        calls.append(1)
        return population_selected_moments(*args, **kwargs)
    config = _profile_config()
    config.pop("profile_use_population_absence")
    config.update(profile_b_grid=[0., .2, .6, 1.], max_population_calls=100)
    out = profile_ext3_exact_roots(observed, config, population_callback=counted)
    assert out["status"] == "roots_found", out["diagnostics"]
    assert any(np.max(np.abs(row["theta"] - theta)) < 1e-6 for row in out["roots"])
    assert len(calls) == out["cost"]["population_calls"] < 100
    assert out["cost"]["absence_evaluations"] > len(calls)


def test_real_uniform_boundary_root_and_external_shared_timeout_retains_discoveries():
    from ihr.stage4_s2_population import population_selected_moments
    config = _profile_config()
    config.pop("profile_use_population_absence")
    config["Q"] = 32
    theta = np.array([0., 0., .3])
    observed = population_selected_moments(20, theta, "EXT3-C10", Q=32)["values"]
    uniform = profile_ext3_exact_roots(observed, config)
    assert uniform["status"] == "roots_found"
    assert any(np.max(np.abs(row["theta"] - theta)) < 1e-6 for row in uniform["roots"])
    theta = np.array([0., .4, 0.])
    observed = population_selected_moments(20, theta, "EXT3-C10", Q=32)["values"]
    calls = []
    def limited(*args, **kwargs):
        calls.append(1)
        if len(calls) > 1:
            raise TimeoutError("external shared limit")
        return population_selected_moments(*args, **kwargs)
    partial = profile_ext3_exact_roots(observed, config, population_callback=limited)
    assert partial["status"] == "budget_exhausted"
    assert partial["diagnostics"]["budget_stop_reason"] == "external shared limit"
    assert len(partial["roots"]) >= 1 and len(partial["branches"]) >= 1
