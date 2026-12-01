"""Preprocessing contracts only: no reconstruction performance is used."""
from itertools import combinations
from pathlib import Path
import gzip
import importlib.util
import json

import pytest

from ihr.io import load_graph, load_truth
from ihr.data import project


def _module(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prep = _module("prepare_real_continuation")
download = _module("download_real_data")


def raw_files(tmp_path, events, times):
    result = {key: tmp_path / (key + ".txt") for key in ["nverts", "simplices", "times"]}
    result["nverts"].write_text("\n".join(str(len(e)) for e in events))
    result["simplices"].write_text("\n".join(str(v) for e in events for v in e))
    result["times"].write_text("\n".join(map(str, times)))
    return result


def test_fixed_windows_keep_nested_sets_filter_large_events_and_isolates(tmp_path):
    paths = raw_files(tmp_path, [[1, 2, 3], [1, 2], [1, 2, 3], [4, 5, 6, 7], [8], [2, 3]],
                      [0, 1, 1, 2, 3, 10])
    entries = prep.prepare_dataset(tmp_path, "test", paths, node_targets=(100,),
                                   window_seconds=10, windows=2, candidate_budget=10)
    first, second = entries
    h = load_truth(tmp_path / first["truth"])
    g = load_graph(tmp_path / first["graph"])
    assert h.n == g.n == 8
    assert h.edges == {(0, 1), (0, 1, 2)}
    assert g.edges == {(0, 1), (0, 2), (1, 2)}
    assert (1, 2) not in h.edges
    assert first["isolated_nodes"] == 5
    assert load_truth(tmp_path / second["truth"]).edges == {(1, 2)}
    report = json.loads((tmp_path / first["preprocessing"]).read_text())
    assert report["filtered"]["above_max_order"] == 1
    assert report["duplicate_events_removed"] == 1
    assert report["selection_policy"]["selection_uses_reconstruction_results"] is False
    assert report["dependence"]["windows_are_independent_networks"] is False


def test_raw_order_permutations_are_same_hyperedge_set(tmp_path):
    paths = raw_files(tmp_path, [[3, 2, 1], [1, 2, 3]], [0, 1])
    info = prep.inspect_raw(**paths)
    assert info["event_count"] == 2
    assert info["unique_ordered_record_count"] == 2
    assert info["unique_event_count_all_sizes"] == 1
    assert info["duplicate_nodes_in_source"] == 0


def test_node_sampling_is_fixed_and_complete_events_are_not_truncated(tmp_path):
    paths = raw_files(tmp_path, [[1, 2, 3, 4], [1, 2]], [0, 1])
    order = prep.fixed_node_order([4, 3, 2, 1], 123)
    assert order == prep.fixed_node_order([1, 2, 3, 4], 123)
    entries = prep.prepare_dataset(tmp_path, "test", paths, seed=123, node_targets=(3,),
                                   window_seconds=10, windows=1, candidate_budget=10)
    h = load_truth(tmp_path / entries[0]["truth"])
    assert h.n == 3
    assert all(len(e) == 2 for e in h.edges)  # never truncate the size-4 event.
    report = json.loads((tmp_path / entries[0]["preprocessing"]).read_text())
    assert report["filtered"]["outside_nodes"] >= 1


def test_observable_candidate_budget_is_only_resource_fallback(tmp_path):
    paths = raw_files(tmp_path, list(combinations(range(1, 5), 2)), [0] * 6)
    entry = prep.prepare_dataset(tmp_path, "test", paths, node_targets=(4, 3, 2),
                                 window_seconds=10, windows=1, candidate_budget=1)[0]
    assert entry["n"] == 3 and entry["higher_candidates"] == 1
    report = json.loads((tmp_path / entry["preprocessing"]).read_text())
    trials = report["selection_policy"]["resource_fallback_trials"]
    assert len(trials) == 2
    assert not trials[0]["windows"][0]["within_budget"]
    assert trials[1]["windows"][0]["within_budget"]
    assert report["selection_policy"]["selected_raw_labels"] == sorted(prep.fixed_node_order([1, 2, 3, 4])[:3])


@pytest.mark.parametrize("corruption", ["node_count", "time_count", "noninteger", "negative_size", "negative_node"])
def test_malformed_full_source_is_rejected_before_window_filtering(tmp_path, corruption):
    paths = raw_files(tmp_path, [[1, 2], [3, 4]], [0, 100])
    if corruption == "node_count": paths["simplices"].write_text("1 2 3")
    elif corruption == "time_count": paths["times"].write_text("0")
    elif corruption == "noninteger": paths["times"].write_text("0 1.5")
    elif corruption == "negative_size": paths["nverts"].write_text("-1 5")
    else: paths["simplices"].write_text("1 2 -3 4")
    with pytest.raises(ValueError): prep.inspect_raw(**paths)


def test_download_gzip_integrity_and_decompression_limit(tmp_path):
    source, target = tmp_path / "raw.gz", tmp_path / "raw.txt"
    with gzip.open(source, "wb") as stream: stream.write(b"1\n2\n3\n")
    record = download.decompress(source, target)
    assert target.read_bytes() == b"1\n2\n3\n" and record["sha256"] == download.sha256(target)
    assert len(download.git_blob_sha1(source)) == 40
    with pytest.raises(ValueError): download.decompress(source, target, max_bytes=2)
    assert target.read_bytes() == b"1\n2\n3\n"  # valid previous output survives a failed attempt.


def test_generated_config_keeps_truth_only_in_dataset_specification():
    entry = {"id": "x", "graph": "graph.json", "truth": "truth.json", "source_dataset": "x",
             "window_index": 0, "statistical_group": "x", "true_by_size": {"3": 99}}
    config = prep.make_config([entry])
    assert config["method_repetitions"] == 3
    assert config["time_limit"] == 180 and config["exploratory_continuation"] is True
    assert config["continuation_authorization"] == "reports/continuation_authorization.json"
    assert config["datasets"][0]["truth"] == "truth.json"
    assert config["datasets"][0]["correlation_group"] == "x"
    assert "true_by_size" not in config["datasets"][0]
    public = config["algorithm"]
    assert "truth" not in json.dumps(public) and "true_by_size" not in json.dumps(public)
    assert public["prior_degree"] == 1.0
    assert public["fit"]["time_limit"] == 170
    assert public["fit"]["final_budget_fraction"] == .25
    assert public["fit"]["learn_pi"] is False
    assert public["fit"]["inner_inference"]["burn_in"] == 100
    assert public["fit"]["inner_inference"]["samples"] == 200
    assert public["fit"]["final_inference"]["burn_in"] == 500
    assert public["fit"]["final_inference"]["samples"] == 1000


@pytest.mark.skipif(not (Path(__file__).resolve().parents[1] / "data/processed/real_continuation_manifest.json").exists(),
                    reason="actual real-data cache is optional in a clean checkout")
def test_actual_prepared_data_provenance_and_complete_event_contract():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "data/processed/real_continuation_manifest.json").read_text())
    assert not manifest["failures"]
    assert len({entry["source_dataset"] for entry in manifest["prepared"]}) >= 2
    selected_by_source, windows_by_source = {}, {}
    for entry in manifest["prepared"]:
        truth, graph = load_truth(root / entry["truth"]), load_graph(root / entry["graph"])
        report = json.loads((root / entry["preprocessing"]).read_text())
        assert 50 <= truth.n <= 150 and truth.n == graph.n
        assert all(2 <= len(e) <= 3 for e in truth.edges)
        assert graph == project(truth)[0]
        assert entry["higher_candidates"] <= prep.CANDIDATE_BUDGET
        assert download.sha256(root / entry["graph"]) == entry["graph_sha256"]
        assert download.sha256(root / entry["truth"]) == entry["truth_sha256"]
        assert report["retained_event_occurrences"] == report["retained_unique_events"] + report["duplicate_events_removed"]
        labels = report["selection_policy"]["selected_raw_labels"]
        source = entry["source_dataset"]
        assert selected_by_source.setdefault(source, labels) == labels
        windows_by_source.setdefault(source, []).append(entry["raw_time_window"])
    for windows in windows_by_source.values():
        ordered = sorted(windows)
        assert all(a[1] <= b[0] for a, b in zip(ordered, ordered[1:]))
