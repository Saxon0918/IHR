"""Prepare fixed, complete-event real-data windows; never fit reconstruction.

Predeclared policy: seed 20261202, node prefixes 100/75/50, two first 4-hour
school windows or two first 30-day email windows, L=3, at most 5000 cliques.
Only the observable candidate budget can activate the fixed node fallback.
"""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import yaml

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from ihr.candidates import enumerate_candidates
from ihr.evaluation import structural_stats
from ihr.io import read_cornell, save_graph, save_truth, sha256_file, write_json

SEED = 20261202
NODE_TARGETS = (100, 75, 50)
CANDIDATE_BUDGET = 5000
WINDOWS = 2
MAX_ORDER = 3
WINDOW_SECONDS = {"contact-primary-school": 4 * 3600,
                  "contact-high-school": 4 * 3600,
                  "email-Eu": 30 * 86400}


def _integer_vector(path):
    try:
        return [int(token) for token in Path(path).read_text().split()]
    except ValueError as exc:
        raise ValueError(f"Cornell integer-vector format violated: {path}") from exc


def inspect_raw(nverts, simplices, times, max_order=3):
    """Validate all records, independently of later node/time/order filtering."""
    counts, nodes, stamps = map(_integer_vector, (nverts, simplices, times))
    if any(k <= 0 for k in counts) or sum(counts) != len(nodes):
        raise ValueError("positive event sizes must sum to the number of node entries")
    if len(stamps) != len(counts):
        raise ValueError("timestamp count must equal event count")
    if not stamps:
        raise ValueError("source dataset must contain events")
    if any(v < 0 for v in nodes):
        raise ValueError("Cornell node identifiers must be nonnegative integers")
    labels = tuple(sorted(set(nodes)))
    unique, ordered_records, by_size, offset, duplicate_nodes = set(), set(), Counter(), 0, 0
    for count in counts:
        original = tuple(nodes[offset:offset + count])
        ordered_records.add(original)
        event = tuple(sorted(set(original)))
        duplicate_nodes += len(original) - len(event)
        offset += count
        unique.add(event)
        by_size[len(event)] += 1
    limited = {e for e in unique if 2 <= len(e) <= max_order}
    projection = {a for e in unique for a in combinations(e, 2)}
    return {"event_count": len(counts), "node_entry_count": len(nodes),
            "node_count": len(labels), "labels": labels,
            "raw_time_min": min(stamps), "raw_time_max": max(stamps),
            "timestamps_nondecreasing": all(a <= b for a, b in zip(stamps, stamps[1:])),
            "unique_event_count_all_sizes": len(unique),
            "unique_ordered_record_count": len(ordered_records),
            "duplicate_nodes_in_source": duplicate_nodes,
            "unique_event_count_sizes_2_to_L": len(limited),
            "projection_edges_all_sizes": len(projection),
            "event_count_by_unique_size": dict(sorted(by_size.items()))}


def fixed_node_order(labels, seed=SEED):
    labels = np.asarray(tuple(sorted(set(labels))), dtype=np.int64)
    return tuple(int(v) for v in np.random.default_rng(seed).permutation(labels))


def prepare_dataset(root, dataset, paths, *, seed=SEED, node_targets=NODE_TARGETS,
                    candidate_budget=CANDIDATE_BUDGET, window_seconds=None,
                    windows=WINDOWS, max_order=MAX_ORDER, expected=None):
    """Return manifest entries for one dataset, with a shared fixed node universe."""
    root = Path(root).resolve()
    if max_order != 3:
        raise ValueError("this declared continuation is restricted to L=3")
    if windows < 1 or candidate_budget < 0 or not node_targets or any(k < 2 for k in node_targets):
        raise ValueError("invalid predeclared resource/window policy")
    duration = WINDOW_SECONDS[dataset] if window_seconds is None else int(window_seconds)
    if duration <= 0:
        raise ValueError("window duration must be positive")
    raw = inspect_raw(paths["nverts"], paths["simplices"], paths["times"], max_order)
    if expected and (raw["node_count"] != expected["nodes"] or raw["event_count"] != expected["events"]):
        raise ValueError("downloaded data counts differ from the official landing-page snapshot")
    order = fixed_node_order(raw["labels"], seed)
    start = raw["raw_time_min"]
    trials, selected, prepared = [], None, None
    used_sizes = set()
    for requested in node_targets:
        count = min(requested, len(order))
        if count in used_sizes:
            continue
        used_sizes.add(count)
        node_subset = order[:count]
        candidates, trial = [], {"requested_nodes": requested, "selected_nodes": count, "windows": []}
        for index in range(windows):
            lo, hi = start + index * duration, start + (index + 1) * duration
            truth, graph, preprocessing = read_cornell(
                paths["nverts"], paths["simplices"], paths["times"], max_order=max_order,
                time_start=lo, time_end=hi, node_subset=node_subset)
            candidate_index = enumerate_candidates(graph, max_order, candidate_budget + 1)
            ok = not candidate_index.truncated and len(candidate_index.candidates) <= candidate_budget
            trial["windows"].append({"index": index, "start": lo, "end": hi,
                                     "candidate_count_observed": len(candidate_index.candidates),
                                     "candidate_count_is_lower_bound": candidate_index.truncated,
                                     "within_budget": ok})
            candidates.append((truth, graph, preprocessing, candidate_index, lo, hi))
        trials.append(trial)
        if all(item["within_budget"] for item in trial["windows"]):
            selected, prepared = tuple(sorted(node_subset)), candidates
            break
    if prepared is None:
        raise RuntimeError("all fixed node-prefix sizes exceeded the declared candidate budget")
    entries = []
    raw_serializable = {k: v for k, v in raw.items() if k != "labels"}
    for index, (truth, graph, preprocessing, candidate_index, lo, hi) in enumerate(prepared):
        identifier = f"{dataset}-w{index:02d}-n{truth.n}"
        output = root / "data/processed" / identifier
        output.mkdir(parents=True, exist_ok=True)
        stats = structural_stats(truth, graph, max_order)
        stats["max_candidate_component"] = max(map(len, candidate_index.components), default=0)
        stats["candidate_component_count"] = len(candidate_index.components)
        retained_occurrences = preprocessing["raw_event_count"] - sum(preprocessing["filtered"].values())
        preprocessing.update({
            "source_dataset": dataset, "source_raw_summary": raw_serializable,
            "selection_policy": {"seed": seed, "node_targets": list(node_targets),
                                 "selected_node_count": truth.n, "selected_raw_labels": list(selected),
                                 "window_duration_seconds": duration, "window_index": index,
                                 "window_count": windows, "candidate_budget": candidate_budget,
                                 "resource_fallback_trials": trials,
                                 "selection_uses_reconstruction_results": False,
                                 "node_universe_fixed_before_event_filtering": True},
            "retained_event_occurrences": retained_occurrences,
            "retained_event_occurrence_fraction": retained_occurrences / raw["event_count"],
            "retained_node_fraction": truth.n / raw["node_count"],
            "retained_unique_limited_event_fraction": len(truth.edges) / raw["unique_event_count_sizes_2_to_L"]
                if raw["unique_event_count_sizes_2_to_L"] else None,
            "dependence": {"source_cluster": dataset, "windows_are_independent_networks": False,
                           "algorithm_seeds_are_independent_networks": False,
                           "time_windows_do_not_overlap": True,
                           "node_universe_shared_across_windows": True},
            "interpretation": "dataset-defined simultaneous-contact cliques or sender/time aggregated email groups; not an independent measurement of irreducible multibody interactions"})
        save_graph(output / "graph.json", graph, max_order)
        save_truth(output / "truth.json", truth, {"source_dataset": dataset,
                   "preprocessing_file": str((output / "preprocessing.json").relative_to(root))})
        write_json(output / "preprocessing.json", preprocessing)
        write_json(output / "structural_stats.json", stats)
        entry = {"id": identifier, "source_dataset": dataset, "window_index": index,
                 "graph": str((output / "graph.json").relative_to(root)),
                 "truth": str((output / "truth.json").relative_to(root)),
                 "preprocessing": str((output / "preprocessing.json").relative_to(root)),
                 "structural_stats": str((output / "structural_stats.json").relative_to(root)),
                 "statistical_group": dataset,
                 "correlation_group": dataset,
                 "n": truth.n, "projection_edges": len(graph.edges),
                 "true_by_size": {str(k): sum(len(e) == k for e in truth.edges) for k in [2, 3]},
                 "higher_candidates": len(candidate_index.candidates),
                 "max_component": stats["max_candidate_component"],
                 "isolated_nodes": preprocessing["isolated_nodes"],
                 "retained_event_occurrence_fraction": preprocessing["retained_event_occurrence_fraction"],
                 "raw_time_window": [lo, hi],
                 "graph_sha256": sha256_file(output / "graph.json"),
                 "truth_sha256": sha256_file(output / "truth.json")}
        entries.append(entry)
        print(json.dumps(entry), flush=True)
    return entries


def make_config(entries):
    """Fixed public settings; no true count/community/probability enters fitting."""
    return {"experiment": "e5", "smoke": True, "seed": SEED, "max_order": 3,
            "exploratory_continuation": True,
            "continuation_authorization": "reports/continuation_authorization.json",
            "repetitions": 1, "method_repetitions": 3, "bootstrap": 2000,
            "time_limit": 180,
            "datasets": [{**{k: entry[k] for k in ["id", "graph", "truth", "source_dataset", "window_index", "statistical_group"]},
                          "correlation_group": entry["source_dataset"]}
                         for entry in entries],
            "analysis_unit_note": "Within-source windows share nodes and are dependent; three method seeds measure algorithm randomness only. Report each window and source, not an independent-window bootstrap.",
            "methods": ["pairwise", "triangles_residual", "maximal_cliques", "estimated_uniform",
                        "estimated_degree", "estimated_degree_block", "klmdl", "young_2021"],
            "algorithm": {"prior_degree": 1.0, "external_iterations": 1000,
                          "fit": {"outer_iterations": 20, "initializations": ["no_high", "greedy", "prior"],
                                  "time_limit": 170, "final_budget_fraction": .25, "learn_pi": False,
                                  "inner_inference": {"chains": 4, "burn_in": 100, "samples": 200, "time_limit": 20},
                                  "final_inference": {"chains": 4, "burn_in": 500, "samples": 1000, "time_limit": 120}},
                          "inference": {"exact_limit": 14, "chains": 4, "burn_in": 500, "samples": 1000,
                                        "max_candidates": CANDIDATE_BUDGET, "time_limit": 120}}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT)
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = json.loads((root / "data/raw/cornell/download_manifest.json").read_text())
    entries, failures = [], []
    for dataset, item in manifest["datasets"].items():
        paths = {}
        try:
            for label, record in item["files"].items():
                path = root / record["uncompressed"]["path"]
                if sha256_file(path) != record["uncompressed"]["sha256"]:
                    raise ValueError(f"raw file checksum changed: {path}")
                paths[label] = path
            entries.extend(prepare_dataset(root, dataset, paths, expected=item["expected_from_landing_page"]))
        except Exception as exc:
            failures.append({"dataset": dataset, "error": f"{type(exc).__name__}: {exc}"})
    write_json(root / "data/processed/real_continuation_manifest.json",
               {"prepared": entries, "failures": failures, "policy_seed": SEED,
                "preparation_action": "download_and_preprocess_only",
                "this_preparation_command_ran_reconstruction": False,
                "source_download_manifest": "data/raw/cornell/download_manifest.json"})
    config_path = root / "configs/e5_real_continuation.yaml"
    config_path.write_text(yaml.safe_dump(make_config(entries), sort_keys=False, allow_unicode=True))
    print(json.dumps({"prepared_windows": len(entries), "datasets": len({e['source_dataset'] for e in entries}),
                      "failures": failures, "config": str(config_path)}))
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
