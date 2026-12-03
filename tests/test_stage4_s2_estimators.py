import copy

import numpy as np
import pytest

from ihr.data import Graph, Hypergraph
from ihr.stage4_s2_bank import FrozenBank
import ihr.stage4_s2_estimators as e


def _fit(theta=(0., .5, .4), legal=True, calls=20):
    return {"theta": list(theta) if legal else None, "legal_output": legal,
        "estimate": {"c": theta[0], "v": theta[1], "b": theta[2]} if legal else None,
        "objective": .1, "status": "ok" if legal else "failed", "resources": {"population_calls": calls},
        "kkt": {"status": "ok"}, "quadrature_audit": {"complete": True}}


@pytest.fixture
def graph():
    return Graph(20, {(0, 1), (0, 2), (1, 2), (3, 4)})


@pytest.fixture
def cheap(monkeypatch):
    monkeypatch.setattr(e, "public_start_grid", lambda n, cfg: [])
    monkeypatch.setattr(e, "solve_box_minimum_distance", lambda *a, **k: _fit())
    monkeypatch.setattr(e, "solve_ext3_profile", lambda *a, **k: _fit())


@pytest.mark.parametrize("bad", [{"true_b": 1}, {"scenario": {}}, {"rho": []},
    {"parameter_bounds": {"lower": [-8, 0, 0], "upper": [5, 6.25, 4], "U": []}},
    {"initializations": [{"true_N3": 0}]}])
def test_graph_interfaces_reject_truth_recursively(graph, bad):
    for fn in (e.fit_ext3, e.fit_ext5, e.fit_common):
        with pytest.raises((ValueError, TypeError)): fn(graph, bad)


def test_no_latent_or_record_input(graph, cheap):
    h = Hypergraph(20, {(0, 1, 2), (3, 4)})
    for fn in (e.fit_ext3, e.fit_ext5, e.fit_common):
        with pytest.raises(TypeError): fn(h)
        with pytest.raises(TypeError): fn({"graph": graph, "truth": h})
        with pytest.raises(TypeError): fn(graph, true_b=1)


def test_same_projection_has_same_numerical_output(graph, cheap, monkeypatch):
    queries = []
    def lookup(pilot, n, bank, cfg, gh, **kw):
        queries.append((tuple(pilot), n, gh, cfg["seed"]))
        return {"weight_scaled": np.eye(5), "weight_fallback": False,
                "raw_covariance": np.eye(9), "status": "ok"}
    monkeypatch.setattr(e, "lookup_pilot_covariance", lookup)
    other = Graph(20, set(reversed(sorted(graph.edges))))
    # These two truths are never passed into the estimator.
    h1, h2 = Hypergraph(20, graph.edges), Hypergraph(20, {(0, 1, 2), (3, 4)})
    assert h1 != h2
    a, b = e.fit_ext5(graph), e.fit_ext5(other)
    for key in ("theta", "estimate", "graph_hash", "public_config_hash", "bank_hash", "method", "fallback"):
        assert a[key] == b[key]
    assert queries[0] == queries[1]
    assert a["truth_accessed"] is False


def test_one_frozen_weight_update_and_total_budget(graph, cheap, monkeypatch):
    calls = []
    W = np.diag([1., 2., 3., 4., 5.])
    def solve(n, observed, name, weight=None, **kw):
        calls.append((weight, copy.deepcopy(kw["public_config"]), kw.get("starts")))
        return _fit(calls=30)
    monkeypatch.setattr(e, "solve_box_minimum_distance", solve)
    monkeypatch.setattr(e, "lookup_pilot_covariance", lambda *a, **k:
        {"weight_scaled": W.copy(), "raw_covariance": np.eye(9), "weight_fallback": False})
    out = e.fit_ext5(graph, {"max_population_calls": 300, "time_limit": 30.})
    assert len(calls) == 2 and calls[0][0] is None
    np.testing.assert_array_equal(calls[1][0], W)
    assert calls[0][1]["max_population_calls"] == 120
    assert calls[1][1]["max_population_calls"] == 180
    assert calls[1][1]["time_limit"] == 15.
    assert calls[1][2] == [[0., .5, .4]]
    assert out["weight_updates"] == 1 and out["total_population_calls"] == 60
    assert out["native_legal_output"] and out["weight_adaptive_to_target_graph"]


def test_failed_weighted_fit_returns_declared_pilot(graph, cheap, monkeypatch):
    outputs = iter([_fit(), _fit(legal=False)])
    monkeypatch.setattr(e, "solve_box_minimum_distance", lambda *a, **k: next(outputs))
    monkeypatch.setattr(e, "lookup_pilot_covariance", lambda *a, **k:
        {"weight_scaled": np.eye(5), "weight_fallback": False})
    out = e.fit_ext5(graph)
    assert out["legal_output"] and not out["native_legal_output"]
    assert out["fallback"] == "EXT5_weighted_to_legal_pilot"
    assert not out["pipeline_stages"]["fixed_weight_refit"]["legal_output"]


def test_ext3_legal_fallback_preserves_native_failure(graph, cheap, monkeypatch):
    monkeypatch.setattr(e, "solve_ext3_profile", lambda *a, **k: _fit(legal=False))
    out = e.fit_ext3(graph)
    assert out["legal_output"] and out["fallback"].startswith("EXT3_to_common_RE3")
    assert not out["pipeline_stages"]["native_profile"]["legal_output"]
    assert out["total_population_calls"] == 40


def test_calibration_failure_never_relabels_identity_as_native(graph, cheap, monkeypatch):
    monkeypatch.setattr(e, "lookup_pilot_covariance", lambda *a, **k:
        {"weight_scaled": np.eye(5), "raw_covariance": None,
         "calibration_status": "resource_failure", "weight_fallback": True})
    out = e.fit_ext5(graph)
    assert out["weight_updates"] == 0 and not out["native_legal_output"]
    assert out["fallback"] == "EXT5_to_pilot_calibration_or_pipeline_budget"


def test_untyped_bank_is_not_an_oracle_path(graph, cheap):
    with pytest.raises(TypeError): e.fit_ext5(graph, bank={"true_theta": [0, 1, 1]})
    with pytest.raises(TypeError): e.fit_common(graph, bank={"covariance": np.eye(9)})


def test_calibration_budget_fallback_is_counted(graph, cheap, monkeypatch):
    monkeypatch.setattr(e, "lookup_pilot_covariance", lambda *a, **k:
        {"weight_scaled": None, "raw_covariance": None, "status": "calibration_budget_unavailable"})
    out = e.fit_ext5(graph, bank=FrozenBank())
    assert out["fallback"] == "EXT5_to_pilot_calibration_or_pipeline_budget"
    assert out["legal_output"] and not out["native_legal_output"]
