import numpy as np
import pytest

from ihr.stage4_s1_exact import exact_discrete_distribution, run_exact_validation


@pytest.mark.parametrize("n", [3, 4])
def test_full_latent_reference_moments_information_missingness_and_strata(n):
    ref = exact_discrete_distribution(n, -1.8, [-.6, .9], [.7, .3], .12)
    assert ref["mass"] == pytest.approx(1, abs=1e-13)
    assert ref["mean"].shape == (9,) and ref["covariance"].shape == (9, 9)
    assert ref["jb_probability_derivative"] == pytest.approx(ref["jb_forced_insertion"], abs=1e-12)
    inner = ref["interior"]
    assert inner["known_moment_information"] <= inner["observed_information"]+1e-10
    assert inner["observed_information"] <= inner["complete_information"]+1e-10
    assert inner["complete_information"] == pytest.approx(inner["observed_information"]+inner["missing_information"], abs=1e-12)
    assert ref["conditional_graph_probabilities"].sum(0) == pytest.approx(np.ones(len(ref["count_probabilities"])))


def test_formal_s1a_exact_runner_has_only_finite_reference_checks():
    result = run_exact_validation({"formula_absolute_tolerance": 1e-10})
    assert result["status"] == "passed", result
    assert result["new_performance_graphs"] == 0
    assert len(result["checks"]) == 6


def test_reference_has_declared_state_budget_and_boundary_support_status():
    with pytest.raises(ValueError, match="state budget"):
        exact_discrete_distribution(4, -1., [-1., 1.], [.5, .5], .1, max_states=20)
    ref = exact_discrete_distribution(3, -np.inf, [0.], [1.], 0.)
    assert not ref["null_absolute_continuity"] and ref["null_UG_information"] is None
    assert "interior" not in ref
