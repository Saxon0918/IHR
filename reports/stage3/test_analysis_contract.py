"""Analysis-only synthetic contracts; these tests generate no research networks."""
import importlib.util
import math
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location("stage3_analysis", Path(__file__).with_name("analyze_stage3.py"))
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def row(method, rep, estimate, *, quality="no_warning", status="returned", b=1.):
    return {"run_id": "stage3_runs/synthetic", "experiment": "d1_core", "generator": "GEN-IID",
        "scenario_id": 0, "scenario": "synthetic", "n": 10, "tau": .5, "b": b, "a_n": 5.,
        "method_id": method, "replicate": rep, "graph_hash": f"graph-{rep}", "truth_hash": f"truth-{rep}",
        "information_regime": "graph_only", "estimated_b": estimate, "quality_status": quality,
        "status": status, "fit_status": "complete", "near_zero_tolerance": 1e-5}


def test_summary_preserves_missing_inapplicable_failure_and_infinite_denominators():
    rows = [row("MOM-RE3", 0, .2, b=0.), row("MOM-RE3", 1, None, b=0., status="numeric_error", quality="failed"),
            row("MOM-RE3", 2, .4, b=0., quality="fit_warning"), row("MOM-RE3", 3, "Infinity", b=0.)]
    result = analysis.summarize(rows)[0]
    assert result["planned_records"] == 4 and result["returned"] == 3
    assert result["estimated_b_defined"] == 3 and result["estimated_b_finite"] == 2
    assert result["estimated_b_infinite"] == 1 and result["estimated_b_undefined"] == 1
    assert result["b_absolute_error_mean"] == math.inf
    assert result["null_model_expected_triples_defined"] == 3
    assert result["actual_structure_fp_evaluated"] is False
    undefined = analysis.summarize([row("PE00-D", 0, None)])[0]
    assert undefined["b_absolute_error_mean"] is None
    assert undefined["b_absolute_error_undefined"] == 1


def test_graph_paired_bootstrap_reproducible_and_quality_subset_conditional():
    rows = []
    for rep, a, b in [(0, .5, .8), (1, 1.4, 2.), (2, 1., 1.5)]:
        rows.extend([row("MOM-RE3", rep, a, quality="fit_warning" if rep == 1 else "no_warning"),
                     row("PE07-D", rep, b)])
    first = analysis.paired(rows, 2000)
    second = analysis.paired(rows, 2000)
    assert first == second
    all_rows = next(r for r in first if r["population"] == "all_returned")
    subset = next(r for r in first if r["population"] == "joint_no_warning")
    assert all_rows["mean_mae_difference_left_minus_right"] == pytest.approx((.3-.6-.5)/3)
    assert all_rows["defined_pairs"] == 3 and subset["defined_pairs"] == 2
    assert subset["planned_graph_pairs"] == 3
    assert not all_rows["noninferiority_confirmed"]
    rows[-1]["graph_hash"] = "different graph"
    with pytest.raises(ValueError, match="identical H/G"):
        analysis.paired(rows, 2000)


def closed_fixture(root):
    directory = root / "stage3_runs/d1_core/synthetic/source"
    directory.mkdir(parents=True)
    config = {"experiment": "d1_core", "repetitions": 3, "methods": ["MOM-RE3", "PE07-D", "PE00-D"],
        "scenarios": [{"id": "synthetic", "generator": "GEN-IID", "n": 10, "tau": .5, "b": 1.}]}
    source = {"source_files": {"synthetic-only": "not research"}, "code_commit": "synthetic-test"}
    source["source_sha256"] = analysis.content_hash(source["source_files"])
    analysis.write(directory / "config.json", config)
    analysis.write(directory / "source_version.json", source)
    records = []
    for rep in range(3):
        instance = directory / "instances" / f"s000-{rep:03d}"
        instance.mkdir(parents=True)
        graph = {"n": 10, "edges": [[0, 1], [0, 2], [1, 2]]}
        truth = {"n": 10, "hyperedges": [[0, 1, 2]]}
        for name, data in (("graph.json", graph), ("truth.json", truth), ("generator_parameters.json", {})):
            analysis.write(instance / name, data)
        meta = {"scenario_id": 0, "scenario": "synthetic", "replicate": rep, "generator": "GEN-IID",
            "n": 10, "tau": .5, "b": 1., "a_n": 5., "graph_seed": rep,
            "graph_hash": analysis.content_hash(graph), "truth_hash": analysis.content_hash(truth),
            "input_files_sha256": {name: analysis.sha(instance / name) for name in
                ("graph.json", "truth.json", "generator_parameters.json")}}
        analysis.write(instance / "instance.json", meta)
        for method in config["methods"]:
            fitted = instance / "fits" / method
            fitted.mkdir(parents=True)
            estimate_b = None if method == "PE00-D" else .7+rep*.2 if method == "MOM-RE3" else .4
            record = {**row(method, rep, estimate_b), **{k: v for k, v in meta.items() if k != "input_files_sha256"},
                "source_sha256": source["source_sha256"], "config_hash": analysis.content_hash(config)}
            diagnostics = {"status": "complete", "converged": True, "scaled_jacobian_singular_values": [3., 2., 1.],
                "scaled_jacobian_condition_number": 3., "quadrature_scaled_error": [.001, .002, .003],
                "profile": [{"b": 0., "objective": .2, "status": "ok"}, {"b": 1., "objective": .1, "status": "ok"}]}
            analysis.write(fitted / "estimate.json", {"kappa3": estimate_b, "diagnostics": diagnostics})
            record["artifacts"] = {"estimate.json": analysis.sha(fitted / "estimate.json")}
            analysis.write(fitted / "record.json", record)
            records.append(record)
    analysis.write(directory / "records.json", records)
    index = {str(p.relative_to(directory)): analysis.sha(p) for p in directory.rglob("*") if p.is_file()}
    analysis.write(directory / "artifact_index.json", index)
    manifest = {"experiment": "d1_core", "status": "completed", "records": len(records),
        "run_id": str(directory.relative_to(root)), "source_sha256": source["source_sha256"],
        "config_hash": analysis.content_hash(config), "artifact_index_sha256": analysis.sha(directory / "artifact_index.json")}
    analysis.write(directory / "run_manifest.json", manifest)
    return directory


def test_closed_run_artifact_and_graph_hashes_verified_before_any_analysis(tmp_path):
    directory = closed_fixture(tmp_path)
    loaded = analysis.load_run(tmp_path, directory / "run_manifest.json")
    assert len(loaded["units"]) == 3 and len(loaded["records"]) == 9
    (directory / "instances/s000-000/graph.json").write_text("changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        analysis.load_run(tmp_path, directory / "run_manifest.json")


def test_unindexed_artifact_is_not_silently_ignored(tmp_path):
    directory = closed_fixture(tmp_path)
    (directory / "unindexed.json").write_text("{}")
    with pytest.raises(ValueError, match="not closed"):
        analysis.load_run(tmp_path, directory / "run_manifest.json")


def test_analysis_only_pipeline_exports_captioned_hashed_figures_and_archived_source(tmp_path):
    closed_fixture(tmp_path)
    output = analysis.run_analysis(tmp_path, bootstrap=2000)
    audit = analysis.read(output / "analysis_audit.json")
    assert audit["status"] == "completed" and audit["figure_count"] >= 3
    assert audit["D2_confirmation_performed"] is False
    assert audit["run_counts"][0]["new_development_graphs"] == 3
    assert audit["run_counts"][0]["historical_reused_graphs"] == 0
    assert (tmp_path / audit["analysis_source"]).exists()
    for name, digest in audit["output_hashes"].items():
        assert analysis.sha(output / name) == digest


def test_odds_plot_keeps_later_large_series_and_full_sd_visible(tmp_path, monkeypatch):
    """The first, small series must not freeze limits that crop later data."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    original_subplots, original_close = plt.subplots, plt.close
    captured = []
    def remember(*args, **kwargs):
        figure, axes = original_subplots(*args, **kwargs)
        captured.append((figure, axes))
        return figure, axes
    monkeypatch.setattr(plt, "subplots", remember)
    monkeypatch.setattr(plt, "close", lambda figure: None)
    units = []
    for tau, level in ((.5, 1.), (1.5, 1000.)):
        for n in (100, 300):
            for replicate, factor in enumerate((.8, 1.2)):
                units.append({"generator": "GEN-ODDS", "tau": tau, "b": 1., "n": n,
                    "replicate": replicate, "false_triangles": level*factor,
                    "false_triangles_per_true_triad": level*factor/100})
    analysis.plots(tmp_path, [], [], [], units, [], [], [], [], [])
    figure, axes = captured[-1]
    expected_upper = 1000. + math.sqrt(2)*200.
    assert axes[0].get_ylim()[1] > expected_upper
    assert axes[1].get_ylim()[1] > expected_upper/100
    original_close(figure)
