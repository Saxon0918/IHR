import gzip
import json
from pathlib import Path
import time

import numpy as np
import pytest

import ihr.stage4_s2_geometry_study as study
from ihr.io import content_hash, dumps, sha256_file, write_json
from ihr.stage4_s2_population import MOMENT_SETS


def _point(n=100, b=1., **changes):
    row = {"n": n, "a": 5., "tau": 1.5, "v": 2.25, "b": b, "kind": "grid",
           "G1": True, "G2": True, "G5": False, "source": "technical_mock"}
    row.update(changes)
    row["point_id"] = content_hash(row)[:20]
    return row


def _population(values=None):
    values = np.array([7., 20., 1., 100., .7, .4, .2, .3, .1]) if values is None else np.asarray(values)
    return {"values_Q64": values.copy(), "values_Q128": values.copy(),
            "jacobian_Q64": np.ones((9, 3)), "jacobian_Q128": np.ones((9, 3)),
            "scaled_moment_delta_inf": 0.}


def _fit_diagnostic(point, *, misleading_return=False, collision=False):
    theta = np.array([0., 2.25, point["b"]])
    values = _population()["values_Q128"]
    fits, inversions = {}, {}
    for name in study.METHODS:
        ix = list(MOMENT_SETS[name])
        candidates = [{"theta": theta.copy(), "values": values[ix], "Q": 128, "source": "technical_exact"}]
        if collision:
            candidates.append({"theta": theta + [0., 0., .3], "values": values[ix], "Q": 128, "source": "technical_far_root"})
        fit = {"theta": theta + ([0., .01, .1] if misleading_return else [0., 0., 0.]),
               "status": "ok", "legal_output": True, "candidates": candidates,
               "estimate": {"c": 0., "v": 2.25, "b": point["b"]}}
        fits[name] = fit
        inversions[name] = study.inversion_diagnostic(fit, theta, values, name)
    return {"point": point, "theta": theta, "status": "completed", "in_public_box": True,
            "population": _population(), "fits": fits, "inversions": inversions,
            "G2": {"exact_profile": {"global_certified": False}, "fixed_background": {"status": "technical_mock"}},
            "resources": {"wall_seconds": 0.}, "new_random_graphs": 0}


def test_plan_has_all_frozen_roles_offgrid_and_corner_counts():
    plan = study.geometry_plan()
    grid = [p for p in plan if p["kind"] == "grid"]
    off = [p for p in plan if p["kind"] == "off_grid"]
    corners = [p for p in plan if p["kind"] == "box_corner"]
    assert len(grid) == 288 and len(off) == 8 and len(corners) == 16
    assert sum(p["G2"] for p in plan) == 24
    assert sum(p["G1"] for p in plan) * 3 == 888
    assert len({p["point_id"] for p in plan}) == len(plan)
    assert {(p["a"], p["v"], p["b"]) for p in off} == set(study.OFF_GRID)
    assert not any(p["G1"] for p in corners)
    assert all(p["G5"] for p in corners)


def test_gate_uses_discovered_true_candidate_not_tie_selected_error_and_only_main_mask():
    records = [_fit_diagnostic(_point(n=n, b=b), misleading_return=True)
               for n in (100, 300) for b in (0., 1.)]
    # A failed weak-background row is outside the frozen Gate B mask.
    records.append({"point": _point(tau=.5), "status": "failed", "fits": {}, "inversions": {}})
    gate = study.gate_B_decision(records)
    assert gate["gate_B"] == "supported"
    assert not gate["uses_returned_estimate_tie_error"]
    records[0] = _fit_diagnostic(_point(n=100, b=0.), collision=True)
    gate = study.gate_B_decision(records)
    assert gate["gate_B"] == "needs_review"
    assert gate["per_candidate"]["EXT3-C10"]["pause_candidate"]
    assert gate["per_candidate"]["EXT3-C10"]["points"][0]["separated_numerical_root"]


def test_unverified_q64_candidate_does_not_pass_accessibility_gate():
    point = _point()
    theta = np.array([0., 2.25, 1.])
    values = _population()["values_Q128"]
    result = study.inversion_diagnostic({"theta": theta, "legal_output": True, "status": "ok",
        "candidates": [{"theta": theta, "values": values[[0, 4, 7]], "Q": 64}]}, theta, values, "EXT3-C10")
    assert not result["true_root_accessible"]
    assert result["nearest_discovered_candidate"] is not None


def test_checkpoint_identity_checksum_and_immutable_failure_evidence(tmp_path):
    path = tmp_path / "point.json.gz"
    identity = {"source_sha256": "a", "config_hash": "b", "input_hash": "c"}
    payload = {"status": "failed", "point": _point(), "array": np.array([1., 2.])}
    study._save_point(path, identity, payload)
    assert study.load_point_checkpoint(path, identity)["status"] == "failed"
    with pytest.raises(FileExistsError):
        study._save_point(path, identity, payload)
    with pytest.raises(ValueError, match="identity mismatch"):
        study.load_point_checkpoint(path, {**identity, "source_sha256": "changed"})
    record = study._read_gzip(path)
    record["payload"]["status"] = "invented_success"
    path.write_bytes(gzip.compress(dumps(record).encode(), mtime=0))
    with pytest.raises(ValueError, match="checksum mismatch"):
        study.load_point_checkpoint(path, identity)


def test_near_collision_search_filters_n_domain_and_rechecks_q128():
    first = _fit_diagnostic(_point(n=100, b=0.))
    second = _fit_diagnostic(_point(n=100, b=1.))
    second["population"]["values_Q64"] = first["population"]["values_Q64"] + .001
    second["population"]["values_Q128"] = first["population"]["values_Q128"] + .002
    outside = _fit_diagnostic(_point(n=100, b=2.))
    outside["in_public_box"] = False
    rows = study.near_collision_rows([first, second, outside])
    defined = [r for r in rows if r.get("Q128_reevaluated")]
    assert defined and all(r["n"] == 100 for r in defined)
    assert all(r["eligible_grid_pairs"] == 1 for r in defined)
    assert all(r["distance_Q128"] == pytest.approx(2 * r["distance_Q64"]) for r in defined)
    assert all(not r["global_injectivity_claim"] for r in rows)


def test_point_worker_passes_only_observed_moments_and_public_grid_to_solvers(monkeypatch):
    point = _point(G2=False)
    j9 = np.arange(27, dtype=float).reshape(9, 3) / 100 + np.eye(9, 3)
    monkeypatch.setattr(study, "alpha_for_background_a", lambda n, a, v, Q=128: -np.log(n - 1))
    def population(n, theta, moment_set, Q=64, jacobian=True):
        return {"values": _population()["values_Q128"], "jacobian": j9}
    monkeypatch.setattr(study, "population_selected_moments", population)
    calls = []
    public_grid = [{"theta": np.array([-1., .36, .2]), "values": np.ones(9)}]
    def fit(n, observed, moment_set=None, public_config=None, *, start_grid=None, **kwargs):
        calls.append((n, np.asarray(observed), start_grid))
        assert start_grid is public_grid
        assert "starts" not in kwargs and "oracle_start" not in kwargs
        return {"status": "technical_mock", "legal_output": False, "candidates": []}
    monkeypatch.setattr(study, "solve_box_minimum_distance", fit)
    monkeypatch.setattr(study, "solve_ext3_profile", lambda n, observed, public_config, *, start_grid:
                        fit(n, observed, public_config=public_config, start_grid=start_grid))
    cfg = study.validate_public_config({"time_limit": .1})
    record = study._point_worker(point, cfg, public_grid, time.monotonic() + 5.)
    assert record["status"] == "completed", record.get("errors")
    assert len(calls) == 3 and record["new_random_graphs"] == 0
    assert record["population"]["reference_population_calls"] == 2


def _historical_fixture(root):
    run = root / "historical-run"
    plan = {}
    for n in (100, 300):
        for tau in (0., .5, 1.5):
            for b in (0., 1.):
                scene = {"n": n, "tau": tau, "b": b}
                sid = content_hash(scene)[:16]
                scene["id"] = sid
                series = run / "series" / sid
                series.mkdir(parents=True)
                X = np.tile(_population()["values_Q128"], (20, 1))
                np.savez_compressed(series / "matrix.npz", X=X,
                    graph_hashes=np.array([content_hash([sid, i]) for i in range(20)]))
                write_json(series / "series_manifest.json", {"role": "EVAL", "matrix_sha256": sha256_file(series / "matrix.npz")})
                plan[sid] = {"scenario": scene, "evaluation": {"directory": str(series.relative_to(run))}}
    write_json(run / "core_plan.json", plan)
    write_json(root / "reports/stage4/s1/results_manifest.json", {"experiments": [
        {"experiment": "s1b_covariance", "status": "completed", "run_id": "historical-run"}]})
    return run


def test_historical_first20_by12_uses_frozen_matrix_hashes_without_refitting(tmp_path):
    run = _historical_fixture(tmp_path)
    rows, metadata = study.historical_feasibility(tmp_path, {})
    assert len(rows) == 240 and metadata["status"] == "completed"
    assert metadata["new_graphs"] == 0 and metadata["refits"] == 0
    assert all(not row["refitted"] and not row["new_independent_graph"] for row in rows)
    matrix = next((run / "series").glob("*/matrix.npz"))
    matrix.write_bytes(matrix.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="checksum mismatch"):
        study.historical_feasibility(tmp_path, {})


def test_controller_low_cost_mock_outputs_and_exact_checkpoint_resume(tmp_path, monkeypatch):
    plan = [_point(n=100, b=0., G2=True), _point(n=300, b=0., G2=False)]
    monkeypatch.setattr(study, "geometry_plan", lambda: plan)
    grid_calls, worker_calls = [], []
    def grid(n, cfg):
        grid_calls.append(n)
        return [{"theta": np.array([-1., .36, .2]), "values": np.ones(9)}]
    def worker(point, cfg, grid, deadline):
        worker_calls.append(point["point_id"])
        return _fit_diagnostic(point, misleading_return=True)
    monkeypatch.setattr(study, "public_start_grid", grid)
    monkeypatch.setattr(study, "_point_worker", worker)
    monkeypatch.setattr(study, "historical_feasibility", lambda root, config:
        ([{"role": "technical_mock", "refitted": False}] * 240, {"status": "completed", "defined": 240}))
    config = {"workers": 1, "phase_wall_budget_seconds": 10., "public_solver_config": {"time_limit": .1}}
    version = {"source_sha256": "technical-source-only"}
    directory = tmp_path / "run"
    summary = study.run_geometry(tmp_path, directory, config, version)
    assert summary["defined"]["point_checkpoints"] == 2 and summary["new_independent_graphs"] == 0
    assert summary["gate_B"] == "needs_review"  # two of four required anchors only
    assert len(grid_calls) == 2 and len(worker_calls) == 2
    for filename in ["geometry_grid.csv", "population_inversion.csv", "profile_branches.json.gz",
                     "near_collisions.csv", "historical_feasibility.csv"]:
        assert (directory / filename).exists()
    resumed = study.run_geometry(tmp_path, directory, config, version)
    assert resumed["defined"]["point_checkpoints"] == 2
    assert len(grid_calls) == 2 and len(worker_calls) == 2
    checkpoints = json.loads((directory / "geometry_checkpoints.json").read_text())
    assert all(item["reused"] for item in checkpoints["checkpoints"])
    with pytest.raises(ValueError, match="source/config changed"):
        study.run_geometry(tmp_path, directory, config, {"source_sha256": "changed"})
