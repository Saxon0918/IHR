"""Deterministic metric contracts; fixtures here are not research experiments."""
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss

from ihr.evaluation import (aggregate, calibration, evaluate, probability_metrics,
                            risk_coverage, structural_stats, wilson_interval)


def graph(n, edges):
    return SimpleNamespace(n=n, edges=set(edges))


def test_empty_metrics_remain_undefined():
    result = evaluate(set(), set(), graph(4, []), scores={}, score_orders=(2, 3))
    for row in result["per_order"].values():
        assert row["f1"] is None and row["jaccard"] is None
        assert row["precision"] is None and row["recall"] is None and row["ap"] is None
        assert row["both_empty"] and row["exact"] == 1
        assert row["strata"]["hidden_recall"] == {"numerator": 0, "denominator": 0, "value": None}
    assert result["global"]["macro_orders"] == []
    assert result["global"]["exact"] == 1
    json.dumps(result, allow_nan=False)


def test_strict_set_metrics_and_projection_are_different():
    g = graph(3, [(0, 1), (0, 2), (1, 2)])
    result = evaluate({(0, 1, 2)}, {(0, 1), (0, 2), (1, 2)}, g)
    assert result["global"]["projection_violation"] == 0
    assert result["global"]["jaccard"] == 0
    assert result["per_order"]["2"]["fn"] == 3
    assert result["per_order"]["3"]["fp"] == 1
    assert result["per_order"]["3"]["strata"]["pure_dyad_fpr"]["value"] == 1
    assert result["per_order"]["3"]["ap"] is None


def test_nested_hidden_and_pair_overlap_strata():
    truth = {(0, 1), (0, 1, 2), (0, 1, 3)}
    g = graph(5, [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3)])
    stats = structural_stats(truth, g)
    assert stats["isolated_nodes"] == 1
    assert stats["per_order"]["2"]["hidden"]["value"] == 1
    assert stats["per_order"]["2"]["nested"]["value"] == 1
    assert stats["pair_overlap_fraction"]["numerator"] == 1
    assert stats["pair_overlap_fraction"]["denominator"] == 5
    result = evaluate({(0, 1, 2), (0, 1, 3)}, truth, g)
    assert result["per_order"]["2"]["strata"]["hidden_recall"]["value"] == 0
    assert result["global"]["projection_violation"] == 0


def test_higher_induced_false_triangle_and_containment_split():
    truth = {(0, 1, 3), (0, 2, 4), (1, 2, 5)}
    observed = {p for edge in truth for p in __import__("itertools").combinations(edge, 2)}
    stats = structural_stats(truth, graph(6, observed))
    assert stats["false_triangle_types"]["higher_induced"] >= 1
    assert stats["false_triangle_types"]["single_higher_containment"] == 0
    truth4 = {(0, 1, 2, 3)}
    complete4 = graph(4, list(__import__("itertools").combinations(range(4), 2)))
    stats4 = structural_stats(truth4, complete4, 4)
    assert stats4["false_triangle_types"]["single_higher_containment"] == 4
    assert stats4["false_triangle_types"]["joint_higher_cover"] == 0


@pytest.mark.parametrize("seed", range(5))
def test_probability_metrics_match_sklearn_including_ties_and_weights(seed):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, 80)
    scores = rng.choice([0.0, 0.1, 0.3, 0.7, 1.0], 80)
    weights = rng.uniform(0.5, 3.0, 80)
    actual = probability_metrics(labels, scores, weights=weights)
    assert actual["ap"] == pytest.approx(average_precision_score(labels, scores, sample_weight=weights), abs=1e-12)
    assert actual["brier"] == pytest.approx(brier_score_loss(labels, scores, sample_weight=weights), abs=1e-12)
    clipped = np.clip(scores, 1e-12, 1 - 1e-12)
    expected = np.average(-labels * np.log(clipped) - (1 - labels) * np.log1p(-clipped), weights=weights)
    assert actual["nll"] == pytest.approx(expected)


def test_implicit_negative_population_matches_explicit_array():
    sparse = probability_metrics([1, 0, 1], [0.8, 0.2, 0], implicit_negatives=997)
    full = probability_metrics([1, 0, 1] + [0] * 997, [0.8, 0.2, 0] + [0] * 997)
    for name in ("ap", "brier", "nll", "prevalence", "positive_brier", "negative_brier"):
        assert sparse[name] == pytest.approx(full[name])
    assert sparse["zero_one_reverse_errors"] == 1
    assert sparse["nll_is_theoretically_infinite"]


def test_full_universe_uses_combinatorics_and_unscored_true_default():
    n = 10000
    g = graph(n, [(0, 1), (0, 2), (1, 2)])
    result = evaluate(set(), {(0, 1, 2)}, g, scores={}, score_orders=(3,))
    row = result["per_order"]["3"]
    assert row["universe_size"] == math.comb(n, 3)
    assert row["brier"] == pytest.approx(1 / math.comb(n, 3))
    assert row["ap"] == pytest.approx(1 / math.comb(n, 3))
    assert row["fn"] == 1
    assert row["candidate_recall"]["value"] == 0


def test_feasible_metrics_have_shared_hard_negatives_and_complete_set_fn():
    g = graph(4, [(0, 1), (0, 2), (1, 2)])
    truth = {(0, 1, 2), (1, 2, 3)}  # second edge is not observed: noisy test
    full = evaluate(set(), truth, g, scores={(0, 1, 2): 0.8})
    feasible = evaluate(set(), truth, g, scores={(0, 1, 2): 0.8}, universe="feasible")
    assert full["per_order"]["3"]["universe_size"] == 4
    assert feasible["per_order"]["3"]["universe_size"] == 1
    assert full["per_order"]["3"]["fn"] == feasible["per_order"]["3"]["fn"] == 2
    assert feasible["per_order"]["3"]["ap"] == 1
    assert full["per_order"]["3"]["ap"] < 1


def test_binary_ap_is_labeled_and_missing_positive_is_not_removed():
    result = evaluate({(0, 1, 2)}, {(0, 1, 2), (0, 1, 3)},
                      graph(4, list(__import__("itertools").combinations(range(4), 2))),
                      scores={(0, 1, 2): 1})
    row = result["per_order"]["3"]
    assert row["ap_kind"] == "binary_score_ap"
    assert row["ap"] == pytest.approx(0.75)


def test_high_order_only_scores_do_not_fabricate_dyad_calibration():
    g = graph(3, [(0, 1), (0, 2), (1, 2)])
    result = evaluate({(0, 1, 2)}, {(0, 1, 2), (0, 1)}, g,
                      scores={(0, 1, 2): 0.7})
    dyad = result["per_order"]["2"]
    assert dyad["fn"] == 1  # Set metrics still exist.
    assert not dyad["scores_available"]
    assert dyad["ap"] is dyad["brier"] is dyad["nll"] is None
    assert dyad["calibration"] is dyad["risk_coverage"] is None
    assert result["per_order"]["3"]["scores_available"]


def test_explicit_empty_scores_mean_known_zero_only_for_declared_orders():
    g = graph(4, [])
    absent = evaluate(set(), set(), g, scores={})
    known_zero = evaluate(set(), set(), g, scores={}, score_orders=(2, 3))
    assert absent["per_order"]["3"]["brier"] is None
    assert known_zero["per_order"]["3"]["brier"] == 0
    assert known_zero["per_order"]["3"]["calibration"]["mass"] == 4
    assert known_zero["score_orders"] == [2, 3]


def test_invalid_score_availability_declarations_fail():
    with pytest.raises(ValueError):
        evaluate(set(), set(), graph(4, []), scores=None, score_orders=(3,))
    with pytest.raises(ValueError):
        evaluate(set(), set(), graph(4, []), scores={}, score_orders=(4,))


def test_zero_score_enumerated_candidate_is_not_reported_as_missing():
    g = graph(3, [(0, 1), (0, 2), (1, 2)])
    truth = {(0, 1, 2)}
    result = evaluate(set(), truth, g, scores={}, score_orders=(3,), method_candidates=truth)
    row = result["per_order"]["3"]
    assert row["candidate_recall"] == {"numerator": 1, "denominator": 1, "value": 1}
    assert row["candidate_recall_source"] == "method_candidates"
    assert row["scored_positive_coverage"]["value"] == 0
    assert row["method_candidate_count"] == 1
    assert row["fn"] == 1 and row["brier"] == 1
    assert row["nll_is_theoretically_infinite"]


def test_omitted_true_candidate_remains_false_negative_and_zero_recall():
    g = graph(4, list(__import__("itertools").combinations(range(4), 2)))
    truth = {(0, 1, 2)}
    support = {(0, 1, 3)}
    result = evaluate(set(), truth, g, scores={(0, 1, 3): .8}, score_orders=(3,),
                      method_candidates=support)
    row = result["per_order"]["3"]
    assert row["candidate_recall"]["value"] == 0
    assert row["scored_positive_coverage"]["value"] == 0
    assert row["fn"] == 1 and row["true_count"] == 1


def test_sparse_zero_dyad_and_comparison_universe_are_distinct_supports():
    g = graph(3, [(0, 1), (0, 2), (1, 2)])
    truth = {(0, 1), (0, 1, 2)}
    support = {(0, 1), (0, 1, 2)}
    result = evaluate(set(), truth, g, scores={(0, 1, 2): .8}, score_orders=(2, 3),
                      method_candidates=support, universe="feasible",
                      candidate_universe={(0, 2), (0, 1, 2)})
    dyad = result["per_order"]["2"]
    assert dyad["candidate_recall"]["value"] == 1
    assert dyad["scored_positive_coverage"]["value"] == 0
    assert dyad["fn"] == 1
    # The common comparison universe excludes this dyad, without redefining
    # the method's candidate support or the complete-set false negative.
    assert dyad["universe_size"] == 1 and dyad["positive_mass"] == 0
    assert result["per_order"]["3"]["scored_positive_coverage"]["value"] == 1


def test_method_candidate_recall_keeps_legacy_default_explicit():
    g = graph(3, [(0, 1), (0, 2), (1, 2)])
    truth = {(0, 1, 2)}
    legacy = evaluate(set(), truth, g, scores={}, score_orders=(3,))
    assert legacy["per_order"]["3"]["candidate_recall"]["value"] == 0
    assert legacy["per_order"]["3"]["candidate_recall_source"] == "scored_keys_legacy"
    baseline = evaluate(set(), truth, g)
    assert baseline["per_order"]["3"]["candidate_recall_source"] == "shared_universe_legacy"


def test_equal_mass_calibration_preserves_counts_and_tie_mass():
    result = calibration([1, 0, 1], [0.7, 0.7, 0.7], implicit_negatives=97)
    assert len(result["bins"]) == 10
    assert sum(row["count"] for row in result["bins"]) == 100
    assert sum(row["positive_count"] for row in result["bins"]) == pytest.approx(2)
    assert result["bins"][-1]["count"] == 10
    assert result["tie_policy"] == "proportional_split"


def test_risk_coverage_retains_confidence_ties_and_positive_curve():
    result = risk_coverage([1, 0, 1, 0], [0.9, 0.1, 0.6, 0.4])
    assert result["curve"][-1]["coverage"] == 1
    assert result["curve"][-1]["risk"] == 0
    assert result["positive_prediction_curve"][-1]["retained_true_recall"] == 1


def _metric(true, errors, f1, exact):
    return {"global": {"exact": exact}, "per_order": {"3": {"tp": true - errors,
            "fp": 0, "fn": errors, "true_count": true, "f1": f1, "exact": exact}}}


def test_network_aggregation_ratio_of_sums_and_failure_retention():
    records = [
        {"method": "a", "instance_id": "one", "metrics": _metric(1, 1, 0, 0)},
        {"method": "a", "instance_id": "one", "metrics": _metric(1, 1, 0, 0)},
        {"method": "a", "instance_id": "two", "metrics": _metric(9, 0, 1, 1)},
        {"method": "a", "instance_id": "bad", "status": "timeout", "metrics": None},
    ]
    result = aggregate(records, bootstrap=100)
    row = result["groups"][0]
    assert row["n_networks"] == 2
    assert row["n_runs"] == 4 and row["run_success_rate"] == 0.75
    assert row["metrics"]["normalized_risk_3"]["mean"] == 0.1
    assert row["metrics"]["f1_3"]["mean"] == 0.5
    assert row["metrics"]["exact"]["ci_method"] == "wilson_network_bernoulli"
    json.dumps(result, allow_nan=False)


def test_paired_comparisons_do_not_mix_oracle_and_unsupervised():
    records = []
    for method, regime in [("a", "unsupervised"), ("b", "unsupervised"), ("oracle", "oracle")]:
        for i in range(3):
            records.append({"method": method, "information_regime": regime, "instance_id": str(i),
                            "metrics": _metric(2, int(method == "b"), float(method != "b"), 1)})
    result = aggregate(records, bootstrap=100)
    assert len(result["paired_differences"]) == 1
    assert result["paired_differences"][0]["n_common_networks"] == 3
    assert result["paired_differences"][0]["metrics_left_minus_right"]["f1_3"]["mean"] == 1


def test_wilson_zero_success_is_not_zero_probability():
    low, high = wilson_interval(0, 20)
    assert low == pytest.approx(0, abs=1e-14)
    assert 0 < high < 0.2


@pytest.mark.parametrize("bad", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_scores_rejected(bad):
    with pytest.raises(ValueError):
        probability_metrics([0], [bad])


def test_plot_exports_real_test_metrics_and_analytic_regions(tmp_path, monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    from ihr.plotting import plot_calibration, plot_phase_regions, plot_risk_coverage
    result = probability_metrics([1, 0, 1, 0], [0.9, 0.1, 0.6, 0.4])
    calibration_files = plot_calibration(result["calibration"], tmp_path / "calibration")
    risk_files = plot_risk_coverage(result["risk_coverage"], tmp_path / "risk")
    phases = plot_phase_regions(tmp_path, points=9)
    for files in [calibration_files, risk_files, *phases.values()]:
        assert Path(files["png"]).stat().st_size > 100
        assert Path(files["pdf"]).stat().st_size > 100
        manifest = json.loads(Path(files["manifest.json"]).read_text())
        assert manifest["publisher_requirements"] == "not_selected_or_verified"
    with pytest.raises(FileExistsError):
        plot_calibration(result["calibration"], tmp_path / "calibration")


def test_e3_plot_rejects_mixed_network_sizes(tmp_path):
    from ihr.plotting import plot_e3
    fixtures = [{"method": "fixture", "sigma_u": 0, "f1_3": 0.2, "n": 50},
                {"method": "fixture", "sigma_u": 1, "f1_3": 0.3, "n": 100}]
    with pytest.raises(ValueError, match="mixes n conditions"):
        plot_e3(fixtures, tmp_path / "mixed")


def test_empirical_phases_use_network_ratio_and_grey_missing_cells(tmp_path):
    import pandas as pd
    from ihr.plotting import plot_empirical_phase_maps
    common = {"n": 50, "method": "fixture", "decision": "marginal_0.5", "information_regime": "fixture"}
    rows = [
        {**common, "instance_id": "a", "delta2": -.4, "delta3": -.4, "status": "ok", "exact": 0,
         "fp_2": 0, "fn_2": 1, "true_count_2": 1, "fp_3": 0, "fn_3": 1, "true_count_3": 1},
        {**common, "instance_id": "a", "delta2": -.4, "delta3": -.4, "status": "ok", "exact": 0,
         "fp_2": 0, "fn_2": 1, "true_count_2": 1, "fp_3": 0, "fn_3": 1, "true_count_3": 1},
        {**common, "instance_id": "b", "delta2": -.4, "delta3": -.4, "status": "ok", "exact": 1,
         "fp_2": 0, "fn_2": 0, "true_count_2": 9, "fp_3": 0, "fn_3": 0, "true_count_3": 9},
        {**common, "instance_id": "failed", "delta2": .2, "delta3": -.4, "status": "timeout"},
    ]
    result = plot_empirical_phase_maps(rows, tmp_path, bootstrap=100, grid_delta2=[-.4, .2], grid_delta3=[-.4, .2])
    table = pd.read_csv(result[0]["files"]["csv"])
    observed = table[table.cell_status == "observed"].iloc[0]
    assert observed["joint_exact_rate"] == .5
    assert observed["usable_networks"] == 2 and observed["usable_runs"] == 3
    assert observed["normalized_risk_2"] == pytest.approx(.1)
    assert observed["joint_exact_ci95_low"] < .5 < observed["joint_exact_ci95_high"]
    assert len(table) == 4
    assert table[table.cell_status == "failed"]["joint_exact_rate"].isna().all()
    assert table[table.cell_status == "not_computed"]["normalized_risk_3"].isna().all()
    manifest = json.loads(Path(result[0]["files"]["manifest.json"]).read_text())
    assert manifest["parameters"]["analytic_design_only"] is False
    assert manifest["parameters"]["interpolation"] == "none"


def test_all_failed_empirical_grid_does_not_turn_into_zero_success(tmp_path):
    import pandas as pd
    from ihr.plotting import plot_empirical_phase_maps
    rows = [{"n": 50, "method": "fixture", "decision": "marginal_0.5", "instance_id": "bad",
             "delta2": .2, "delta3": .2, "status": "failed"}]
    result = plot_empirical_phase_maps(rows, tmp_path, bootstrap=0)
    table = pd.read_csv(result[0]["files"]["csv"])
    assert table["joint_exact_rate"].isna().all()
    assert table["normalized_risk_2"].isna().all()
    assert table["usable_networks"].iloc[0] == 0
