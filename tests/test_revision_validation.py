from itertools import combinations

import numpy as np
import pytest

from ihr.data import Graph
from ihr.revision_validation import (enumerate_latent_distribution, reference_posterior,
                                     brute_expected_f1, run_revision_validation)


def test_full_h_independent_reference_enumerates_n4_and_normalizes():
    ref = enumerate_latent_distribution(4, .15, .2)
    assert ref["d"].shape == (1024, 6)
    assert ref["z"].shape == (1024, 4)
    assert ref["mass"].sum() == pytest.approx(1.)
    assert len(np.unique(ref["graph_codes"])) == 64
    assert np.all(ref["w"] == ref["d"] + ref["z"] @ ref["incidence"].T)


def test_reference_posterior_matches_direct_n3_triangle_explanation():
    ref = enumerate_latent_distribution(3, .1, .05)
    result = reference_posterior(ref, Graph(3, combinations(range(3), 2)))
    evidence = .05 + .95 * .1**3
    assert result["evidence"] == pytest.approx(evidence)
    assert result["higher_probabilities"][0] == pytest.approx(.05 / evidence)
    assert result["dyad_probabilities"][0] == pytest.approx((.05 * .1 + .95 * .1**3) / evidence)


def test_full_h_budget_and_nonfinite_inputs_are_explicit():
    with pytest.raises(MemoryError): enumerate_latent_distribution(5, .1, .1, max_states=1024)
    with pytest.raises(ValueError): enumerate_latent_distribution(6, .1, .1)
    for bad in (np.nan, np.inf, -.01, 1.01):
        with pytest.raises(ValueError): enumerate_latent_distribution(3, bad, .1)
    ref = enumerate_latent_distribution(3, 0., 0.)
    with pytest.raises(ValueError): reference_posterior(ref, Graph(3, [(0, 1)]))


def test_f1_reference_uses_joint_cardinality_and_empty_rule():
    states = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    a = brute_expected_f1(states, [.6, .1, .1, .2])
    assert a["selected_indices"] == ()
    assert a["expected_f1"] == pytest.approx(.6)
    b = brute_expected_f1(states, [.6, .1, .1, .2], empty_empty=0)
    assert b["selected_indices"] == (0, 1)
    with pytest.raises(ValueError): brute_expected_f1(states, [.5, np.nan, .1, .4])


def test_validation_reports_exact_coverage_and_never_invents_unrun_regressions(tmp_path):
    report = run_revision_validation(tmp_path, {"n_values": [3, 4], "max_observed_graphs": 4,
                                             "run_em_check": False, "run_historical_tests": False})
    assert report["status"] in ("partial", "passed")
    assert set(report["checks"]) == {f"R0-{i:02d}" for i in range(1, 15)}
    assert report["checks"]["R0-07"]["status"] == "not_run"
    assert report["checks"]["R0-14"]["status"] == "not_run"
    assert not report["gate_a_passed"]
    assert report["checks"]["R0-06"]["maximum_absolute_error"] < 1e-10
    assert (tmp_path / "reports/revision/r0_report.json").is_file()


def test_validation_marks_budget_skips_and_em_partial_coverage(tmp_path):
    report = run_revision_validation(tmp_path, {"n_values": [5], "max_latent_states": 1024,
                                             "max_observed_graphs": 2, "run_em_check": True,
                                             "full_n5_cases": 1})
    assert len(report["full_h_coverage"]) == 1
    assert all(row["status"] == "resource_skipped" for row in report["full_h_coverage"])
    assert report["checks"]["R0-01"]["status"] == "not_run"
    assert report["checks"]["R0-07"]["status"] == "partial"
    assert report["checks"]["R0-13"]["status"] == "partial"
