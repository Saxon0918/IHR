"""Analyze completed authorized continuation runs without launching inference.

All completed-score and predeclared quality subsets are retained separately.
Synthetic paired bootstrap units are networks, never individual candidates.
Real windows and the three-replicate efficiency grid remain descriptive.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import yaml

from ihr.evaluation import wilson_interval, probability_metrics
from ihr.io import write_json, sha256_file, load_graph, content_hash
from ihr.candidates import enumerate_candidates
from ihr.plotting import _style, _export


PROJECT = Path(__file__).resolve().parents[1]
BASE_SEED = 20261202
RESAMPLES = 2000
SCOPES = ("all_completed", "quality_no_warning")
METRICS = ("f1_2", "f1_3", "ap_3", "recall_3", "precision_3", "fp_3", "brier_2", "brier_3",
           "nll_2", "nll_3", "feasible_ap_3", "feasible_brier_3", "feasible_nll_3", "exact",
           "projection_violation", "projection_violation_true_graph", "hidden_recall_2", "hidden_recall_3",
           "false_clique_fpr_3", "candidate_recall_3", "normalized_risk_2", "normalized_risk_3", "final_pi_3")


def _scalar(value):
    return isinstance(value, (str, int, float, bool)) or value is None


def flatten(metrics, prefix=""):
    result = {}
    for key, value in metrics.get("global", {}).items():
        if _scalar(value):
            result[prefix + key] = value
    for order, values in metrics.get("per_order", {}).items():
        for key, value in values.items():
            if _scalar(value):
                result[f"{prefix}{key}_{order}"] = value
        for name in ("candidate_recall", "scored_positive_coverage"):
            fraction = values.get(name)
            if isinstance(fraction, dict):
                result[f"{prefix}{name}_{order}"] = fraction.get("value")
                for kind in ("numerator", "denominator"):
                    result[f"{prefix}{name}_{order}_{kind}"] = fraction.get(kind)
        if values.get("candidate_recall_source") != "method_candidates":
            # Preserve backward-compatible evaluator output as a legacy field,
            # but do not plot it as an external algorithm's known search support.
            result[f"{prefix}legacy_candidate_recall_{order}"] = result.get(f"{prefix}candidate_recall_{order}")
            result[f"{prefix}candidate_recall_{order}"] = None
        for name, fraction in values.get("strata", {}).items():
            result[f"{prefix}{name}_{order}"] = fraction.get("value")
    return result


def primary_decision(method, config):
    implementation = config.get("method_settings", {}).get(method, {}).get("implementation_method", method)
    if implementation.startswith("local_"):
        return "local_threshold_residual"
    if implementation.startswith(("estimated_", "oracle_")) or implementation == "public_uniform":
        return "marginal_0.5"
    return "set"


def _stream(context):
    encoded = json.dumps(context, sort_keys=True, default=str).encode()
    # A 32-bit seed remains exactly representable even in a CSV column that
    # has null entries and is consequently read back as float64.
    seed = int.from_bytes(hashlib.sha256(encoded).digest()[:4], "little") ^ BASE_SEED
    return np.random.default_rng(seed), seed


def _mean(values):
    finite = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(finite)) if finite else None


def bootstrap_scalar(values, identities, context, inferential=True, exact=False):
    pairs = [(identity, float(value)) for identity, value in zip(identities, values)
             if value is not None and np.isfinite(value)]
    ids = [p[0] for p in pairs]
    values = np.asarray([p[1] for p in pairs])
    result = {"value": float(values.mean()) if len(values) else None,
              "n_defined": len(values), "ci95_low": None, "ci95_high": None,
              "median": float(np.median(values)) if len(values) else None,
              "minimum": float(values.min()) if len(values) else None,
              "maximum": float(values.max()) if len(values) else None,
              "ci_method": "descriptive_no_independence_claim", "bootstrap_seed": None}
    if not inferential or not len(values):
        return result
    if exact and np.isin(values, [0, 1]).all():
        result["ci95_low"], result["ci95_high"] = wilson_interval(float(values.sum()), len(values))
        result["ci_method"] = "wilson_independent_network_bernoulli"
    elif len(values) >= 3:
        rng, seed = _stream([context, ids])
        draws = rng.integers(0, len(values), size=(RESAMPLES, len(values)))
        result["ci95_low"], result["ci95_high"] = np.quantile(values[draws].mean(axis=1), [.025, .975]).tolist()
        result["ci_method"] = "network_percentile_bootstrap"
        result["bootstrap_seed"] = seed
    else:
        result["ci_method"] = "n_below_3_descriptive_only"
    return result


def ratio_risk(networks, order, context, inferential=True):
    usable = [(identity, r) for identity, r in networks.items() if all(r.get(f"{field}_{order}") is not None
                                                                           for field in ("fp", "fn", "true_count"))]
    ids = [identity for identity, _ in usable]
    errors = np.asarray([r[f"fp_{order}"] + r[f"fn_{order}"] for _, r in usable], dtype=float)
    counts = np.asarray([r[f"true_count_{order}"] for _, r in usable], dtype=float)
    denominator = float(counts.sum())
    result = {"value": float(errors.sum() / denominator) if denominator else None,
              "sum_errors": float(errors.sum()), "sum_true": denominator, "n_defined": len(usable),
              "ci95_low": None, "ci95_high": None, "ci_method": "ratio_of_sums_descriptive",
              "bootstrap_seed": None}
    if inferential and len(usable) >= 3 and denominator:
        rng, seed = _stream([context, ids])
        indices = rng.integers(0, len(usable), (RESAMPLES, len(usable)))
        den = counts[indices].sum(axis=1)
        valid = den > 0
        if valid.any():
            result["ci95_low"], result["ci95_high"] = np.quantile(errors[indices].sum(axis=1)[valid] / den[valid], [.025, .975]).tolist()
        result.update(ci_method="network_bootstrap_ratio_of_sums", bootstrap_seed=seed,
                      bootstrap_valid_resamples=int(valid.sum()))
    return result


def network_average(rows, scope):
    retained = [r for r in rows if r.get("status") == "ok" and r.get("has_metrics") and
                (scope == "all_completed" or r.get("quality_status") == "no_warning")]
    grouped = defaultdict(list)
    for row in retained:
        grouped[str(row["instance_id"])].append(row)
    averaged = {}
    numeric = set(METRICS) | {f"{key}_{k}" for k in (2, 3) for key in ("tp", "fp", "fn", "true_count")}
    numeric |= {"wall_seconds", "cpu_seconds", "peak_rss_bytes", "evaluation_seconds"}
    for identity, items in grouped.items():
        for order in (2, 3):
            counts = {r.get(f"true_count_{order}") for r in items if r.get(f"true_count_{order}") is not None}
            if len(counts) > 1:
                raise ValueError("The same instance has inconsistent truth counts across algorithm seeds")
        averaged[identity] = {key: _mean(r.get(key) for r in items) for key in numeric}
        averaged[identity].update(base_instance_id=items[0].get("base_instance_id", identity),
                                 paired_background_id=items[0].get("paired_background_id"),
                                 algorithm_seeds=len(items))
    return averaged


def _resolve_shared_fit_source(source, root):
    """Prefer a restored run under this project, retaining the saved source text."""
    if not source:
        return None, "missing_source"
    saved = Path(source)
    if "runs" in saved.parts:
        relative = Path(*saved.parts[saved.parts.index("runs"):])
        current = Path(root) / relative
        if (current / "fitted_background.json").is_file():
            return current, "current_project_runs"
    # Old result formats may reference a source outside the run tree. Keep the
    # original-path fallback without changing the immutable diagnostic record.
    if (saved / "fitted_background.json").is_file():
        return saved, "original_saved_path"
    return None, "source_unavailable"


def shared_fit_audit(directory, flat, root=None):
    """Verify local/global parameter identity and keep borrowed cost explicit."""
    root = PROJECT if root is None else Path(root)
    audit = []
    for row in flat:
        if not row["method"].startswith("local_estimated_") or row["decision"] != row["primary_decision"]:
            continue
        output = directory / "instances" / row["instance_id"] / row["method"] / str(row["method_seed"])
        diag_path = output / "diagnostics.json"
        diagnostics = json.loads(diag_path.read_text()) if diag_path.exists() else {}
        source = diagnostics.get("shared_fit_source")
        reference, resolution = _resolve_shared_fit_source(source, root)
        reference_file = reference / "fitted_background.json" if reference is not None else None
        source_hash = None
        if reference_file is not None and reference_file.exists():
            # M4/M5 operate only on small/medium graphs. The saved parameter
            # hash is read; truth does not enter this verification.
            source_hash = json.loads(reference_file.read_text()).get("parameter_sha256")
        own_hash = row.get("fitted_parameter_sha256") or diagnostics.get("fitted_parameter_sha256")
        borrowed = diagnostics.get("shared_fit_wall_seconds")
        audit.append({"run_id": row["run_id"], "condition_id": row["condition_id"], "instance_id": row["instance_id"],
            "method": row["method"], "status": row["status"], "quality_status": row.get("quality_status"),
            "method_seed": row["method_seed"], "shared_fit_source": source,
            "shared_fit_resolved_source": str(reference) if reference is not None else None,
            "shared_fit_resolution": resolution,
            "local_parameter_sha256": own_hash, "global_parameter_sha256": source_hash,
            "same_parameter_hash": bool(own_hash and source_hash and own_hash == source_hash),
            "local_incremental_wall_seconds": row.get("wall_seconds"), "borrowed_fit_wall_seconds": borrowed,
            "accounted_shared_plus_incremental_seconds": row.get("wall_seconds", 0) + borrowed if borrowed is not None else None,
            "shared_fit_cost_excluded_from_wall_seconds": diagnostics.get("shared_fit_cost_excluded_from_wall_seconds"),
            "note": "Cost sum is accounting, not a measured independent rerun latency."})
    return audit


def comparisons(config):
    if config["experiment"] == "e2":
        return [("estimated_degree_block", "estimated_uniform", "nonindependent_background_stress"),
                ("estimated_degree_block", "local_estimated_degree_block", "global_vs_local_shared_fit"),
                ("estimated_uniform", "triangles_residual", "uniform_vs_triangle_stress")]
    if config["experiment"] == "e3":
        return [("oracle_heterogeneous", "oracle_uniform", "Oracle_background_diagnostic"),
                ("estimated_degree_block", "estimated_uniform", "estimated_background_model"),
                ("estimated_degree_block", "local_estimated_degree_block", "global_vs_local_shared_fit"),
                ("estimated_degree", "estimated_uniform", "degree_component_exploratory"),
                ("estimated_block", "estimated_uniform", "block_component_exploratory")]
    if config["experiment"] == "e4" and config.get("condition_mode") == "ablation":
        reference = "estimated_degree_block_fixed_multistart"
        return [(method, reference, "predeclared_sensitivity") for method in config["methods"] if method != reference]
    if config["experiment"] == "e4":
        return [("oracle_heterogeneous", "oracle_heterogeneous_hard", "known_noise_adaptation_diagnostic"),
                ("oracle_heterogeneous", "oracle_uniform", "known_noise_background_diagnostic")]
    return []


def paired_result(left, right, metric, context, inferential=True):
    common = sorted(set(left) & set(right))
    if metric.startswith("normalized_risk_"):
        order = metric.rsplit("_", 1)[1]
        needed = [f"{key}_{order}" for key in ("fp", "fn", "true_count")]
        ids = [i for i in common if all(left[i].get(k) is not None and right[i].get(k) is not None for k in needed)]
        if not ids:
            return {"value": None, "n_defined": 0, "ci95_low": None, "ci95_high": None, "ci_method": "undefined"}
        le = np.asarray([left[i][needed[0]] + left[i][needed[1]] for i in ids])
        re = np.asarray([right[i][needed[0]] + right[i][needed[1]] for i in ids])
        lc = np.asarray([left[i][needed[2]] for i in ids]); rc = np.asarray([right[i][needed[2]] for i in ids])
        value = float(le.sum() / lc.sum() - re.sum() / rc.sum()) if lc.sum() and rc.sum() else None
        result = {"value": value, "n_defined": len(ids), "ci95_low": None, "ci95_high": None,
                  "ci_method": "paired_difference_of_ratio_of_sums", "paired_ids": ids}
        if inferential and len(ids) >= 3 and value is not None:
            rng, seed = _stream([context, ids]); draws = rng.integers(0, len(ids), (RESAMPLES, len(ids)))
            ld = lc[draws].sum(axis=1); rd = rc[draws].sum(axis=1); valid = (ld > 0) & (rd > 0)
            if valid.any():
                differences = le[draws].sum(axis=1)[valid] / ld[valid] - re[draws].sum(axis=1)[valid] / rd[valid]
                result["ci95_low"], result["ci95_high"] = np.quantile(differences, [.025, .975]).tolist()
            result.update(bootstrap_seed=seed, bootstrap_valid_resamples=int(valid.sum()))
        return result
    ids = [i for i in common if left[i].get(metric) is not None and right[i].get(metric) is not None]
    values = [left[i][metric] - right[i][metric] for i in ids]
    result = bootstrap_scalar(values, ids, context, inferential=inferential)
    result["paired_ids"] = ids
    sd = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    result["paired_standardized_effect"] = float(np.mean(values) / sd) if sd else None
    return result


def analyze_run(directory, root):
    config = json.loads((directory / "config.json").read_text())
    manifest_path = directory / "run_manifest.json"
    if not manifest_path.exists():
        from ihr.experiments import specifications
        planned = len(list(specifications(config))) * int(config.get("repetitions", 1)) * len(config["methods"]) * int(config.get("method_repetitions", 1))
        return {"pending": {"directory": str(directory.relative_to(root)), "status": "not_completed",
                            "planned_method_executions": planned}}
    manifest = json.loads(manifest_path.read_text())
    records = json.loads((directory / "records.json").read_text())
    run_id = manifest["run_id"]
    flat = []
    fit_metadata = {}
    for record in records:
        row = {key: value for key, value in record.items() if _scalar(value)}
        row.update(run_id=run_id, experiment=config["experiment"], condition_mode=config.get("condition_mode"),
                   has_metrics=isinstance(record.get("metrics"), dict),
                   primary_decision=primary_decision(record["method"], config))
        dataset = record.get("dataset", {})
        if isinstance(dataset, dict):
            row.update(real_dataset_id=dataset.get("id"), correlation_group=dataset.get("correlation_group"))
        if row["has_metrics"]:
            row.update(flatten(record["metrics"]))
            feasible = directory / "instances" / record["instance_id"] / record["method"] / str(record["method_seed"]) / f"metrics_feasible_{record['decision']}.json"
            if feasible.exists():
                row.update(flatten(json.loads(feasible.read_text()), "feasible_"))
        fit_key = (record["instance_id"], record["method"], record["method_seed"])
        if fit_key not in fit_metadata:
            fit_file = directory / "instances" / record["instance_id"] / record["method"] / str(record["method_seed"]) / "fitted_background.json"
            metadata = {}
            if fit_file.exists():
                obj = json.loads(fit_file.read_text()); fit = obj.get("fit_diagnostics", {})
                pi = obj.get("pi", {})
                metadata = {"final_pi_3": pi.get("3", pi.get(3)),
                    "fit_initializations_requested": len(fit.get("initializations_requested", [])),
                    "fit_initializations_completed": fit.get("initializations_completed"),
                    "fit_selection_rule": fit.get("initialization_selection"),
                    "background_fit_wall_seconds": fit.get("wall_seconds"),
                    "fitted_parameter_sha256": obj.get("parameter_sha256")}
            fit_metadata[fit_key] = metadata
        row.update(fit_metadata[fit_key])
        flat.append(row)
    grouped = defaultdict(list)
    for row in flat:
        grouped[(row["condition_id"], row["method"], row["decision"])].append(row)
    long_summary, networks, network_rows = [], {}, []
    inferential = config["experiment"] not in {"e5", "e6"}
    for (condition, method, decision), rows in grouped.items():
        for scope in SCOPES:
            averaged = network_average(rows, scope)
            networks[(condition, method, decision, scope)] = averaged
            for identity, values in averaged.items():
                network_rows.append({"run_id": run_id, "condition_id": condition, "method": method, "decision": decision,
                                     "scope": scope, "instance_id": identity, **values})
            for metric in METRICS:
                context = [run_id, condition, method, decision, metric]
                if metric.startswith("normalized_risk_"):
                    estimate = ratio_risk(averaged, metric.rsplit("_", 1)[1], context, inferential)
                else:
                    estimate = bootstrap_scalar([r.get(metric) for r in averaged.values()], list(averaged), context,
                                                inferential=inferential, exact=metric == "exact")
                long_summary.append({"run_id": run_id, "condition_id": condition, "method": method,
                    "decision": decision, "is_primary": decision == primary_decision(method, config),
                    "scope": scope, "metric": metric, "n_networks_available": len(averaged), **estimate,
                    "n": rows[0].get("n"), "sigma_u": rows[0].get("sigma_u"), "pure_dyad": rows[0].get("pure_dyad"),
                    "stress_kind": rows[0].get("stress_kind"),
                    "sensitivity": rows[0].get("sensitivity"), "noise_ratio": rows[0].get("noise_ratio"),
                    "statistical_scope": "independent_synthetic_networks" if inferential else "descriptive_only"})
    paired = []
    conditions = sorted({row["condition_id"] for row in flat})
    for condition in conditions:
        condition_rows = [r for r in flat if r["condition_id"] == condition]
        for left, right, purpose in comparisons(config):
            for scope in SCOPES:
                l = networks.get((condition, left, primary_decision(left, config), scope), {})
                r = networks.get((condition, right, primary_decision(right, config), scope), {})
                for metric in ("f1_3", "ap_3", "recall_3", "fp_3", "brier_3", "normalized_risk_2", "normalized_risk_3"):
                    estimate = paired_result(l, r, metric, [run_id, condition, left, right, metric], inferential)
                    paired.append({"run_id": run_id, "condition_id": condition, "left": left, "right": right,
                        "direction": "left_minus_right", "purpose": purpose, "scope": scope, "metric": metric,
                        "n_common_networks": len(set(l) & set(r)), **estimate,
                        "n": condition_rows[0].get("n"), "sigma_u": condition_rows[0].get("sigma_u"),
                        "pure_dyad": condition_rows[0].get("pure_dyad"),
                        "stress_kind": condition_rows[0].get("stress_kind"),
                        "sensitivity": condition_rows[0].get("sensitivity"), "noise_ratio": condition_rows[0].get("noise_ratio"),
                        "analysis": "exploratory; quality selection can change the difficulty distribution"})
    executions = {}
    for row in flat:
        executions[(row["condition_id"], row["instance_id"], row["method"], row["method_seed"])] = row
    coverage = []
    for method in config["methods"]:
        observed = [r for r in executions.values() if r["method"] == method]
        planned = int(manifest["planned_networks"]) * int(config.get("method_repetitions", 1))
        completed = sum(r.get("status") == "ok" for r in observed)
        accepted = sum(r.get("status") == "ok" and r.get("quality_status") == "no_warning" for r in observed)
        coverage.append({"run_id": run_id, "method": method, "planned_executions": planned,
            "recorded_attempts": len(observed), "not_attempted_count": max(0, planned - len(observed)),
            "completed_executions": completed, "quality_accepted_executions": accepted,
            "completion_rate_planned_denominator": completed / planned if planned else None,
            "quality_rate_planned_denominator": accepted / planned if planned else None,
            "status_counts": dict(Counter(r.get("status") for r in observed)),
            "quality_counts": dict(Counter(r.get("quality_status") for r in observed))})
    # Cross-noise comparisons keep the same underlying H paired across channels.
    if config["experiment"] == "e4" and config.get("condition_mode") == "noise":
        primary = [r for r in flat if r["decision"] == r["primary_decision"]]
        strata = {(r.get("n"), r["method"]) for r in primary}
        for n, method in sorted(strata):
            subset = [r for r in primary if r.get("n") == n and r["method"] == method]
            for scope in SCOPES:
                clean = network_average([r for r in subset if r.get("sensitivity") == 1 and r.get("noise_ratio") == 0], scope)
                clean = {r["base_instance_id"]: r for r in clean.values()}
                channels = {(r.get("sensitivity"), r.get("noise_ratio")) for r in subset} - {(1, 0)}
                for s, f in sorted(channels):
                    noisy = network_average([r for r in subset if r.get("sensitivity") == s and r.get("noise_ratio") == f], scope)
                    noisy = {r["base_instance_id"]: r for r in noisy.values()}
                    for metric in ("f1_3", "ap_3", "recall_3", "fp_3", "normalized_risk_3"):
                        estimate = paired_result(noisy, clean, metric, [run_id, n, method, s, f, metric], True)
                        paired.append({"run_id": run_id, "method": method, "n": n, "sensitivity": s, "noise_ratio": f,
                            "scope": scope, "metric": metric, "purpose": "noise_minus_clean_same_base_H",
                            "n_common_networks": len(set(noisy) & set(clean)), "bootstrap_unit": "base_instance_id", **estimate})
    return {"manifest": manifest, "config": config, "flat": flat, "summary": long_summary,
            "networks": network_rows, "paired": paired, "coverage": coverage,
            "executions": list(executions.values()), "shared_fit": shared_fit_audit(directory, flat, root),
            "source": {"run_id": run_id, "records_sha256": sha256_file(directory / "records.json"),
                       "config_sha256": sha256_file(directory / "config.json"),
                       "manifest_sha256": sha256_file(manifest_path)}}


def compare_old_e3(completed, root):
    """Compare the old and continuation Oracle outputs only on identical G,H.

    This is a computational continuation comparison, not an independent test
    set and not an attribution of every code change solely to chain length.
    """
    old = root / "runs/e3/bf3220a90ca518b6/a7ce9c84cdb5"
    if not (old / "records.json").exists():
        return [], [{"status": "old_e3_records_not_found"}]
    old_records = json.loads((old / "records.json").read_text())
    old_config = json.loads((old / "config.json").read_text())
    old_flat = []
    shared_methods = {"oracle_uniform", "oracle_heterogeneous", "local_oracle"}
    for record in old_records:
        if record["method"] not in shared_methods or record["decision"] != primary_decision(record["method"], old_config):
            continue
        row = {k: v for k, v in record.items() if _scalar(v)}
        row["has_metrics"] = isinstance(record.get("metrics"), dict)
        if row["has_metrics"]:
            row.update(flatten(record["metrics"]))
        old_flat.append(row)
    by_graph = {(r.get("input_sha256"), r["method"]): r for r in old_flat}
    truth_cache = {}
    def truth_digest(directory, identity):
        key = (str(directory), identity)
        if key not in truth_cache:
            data = json.loads((directory / "instances" / identity / "truth.json").read_text())
            canonical = {"n": data["n"], "hyperedges": sorted(sorted(e) for e in data["hyperedges"])}
            truth_cache[key] = hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()
        return truth_cache[key]
    paired, pairing = [], []
    for result in completed:
        if result["config"]["experiment"] != "e3" or result["config"].get("background_kind", "degree") != "degree":
            continue
        run_id = result["manifest"]["run_id"]
        directory = root / "runs" / run_id
        groups = defaultdict(lambda: [[], []])
        for row in result["flat"]:
            if row["method"] not in shared_methods or row["decision"] != row["primary_decision"]:
                continue
            before = by_graph.get((row.get("input_sha256"), row["method"]))
            same_truth = before is not None and truth_digest(directory, row["instance_id"]) == truth_digest(old, before["instance_id"])
            pairing.append({"new_run_id": run_id, "method": row["method"], "instance_id": row["instance_id"],
                "old_instance_id": before["instance_id"] if before else None,
                "graph_hash_matches": before is not None, "canonical_truth_matches": same_truth,
                "input_sha256": row.get("input_sha256"), "n": row.get("n"),
                "sigma_u": row.get("sigma_u"), "pure_dyad": row.get("pure_dyad")})
            if not same_truth:
                continue
            key = (row["condition_id"], row["method"])
            groups[key][0].append(row)
            groups[key][1].append({**before, "instance_id": row["instance_id"]})
        for (condition, method), (new_rows, old_rows) in groups.items():
            for scope in SCOPES:
                new_networks = network_average(new_rows, scope)
                old_networks = network_average(old_rows, scope)
                for metric in ("f1_3", "ap_3", "recall_3", "fp_3", "normalized_risk_2", "normalized_risk_3"):
                    estimate = paired_result(new_networks, old_networks, metric,
                                             [run_id, "new_minus_old", condition, method, metric], True)
                    paired.append({"run_id": run_id, "old_run_id": str(old.relative_to(root)),
                        "condition_id": condition, "method": method, "scope": scope, "metric": metric,
                        "direction": "continuation_minus_old", "n_common_networks": len(set(new_networks) & set(old_networks)),
                        "n": new_rows[0].get("n"), "sigma_u": new_rows[0].get("sigma_u"),
                        "pure_dyad": new_rows[0].get("pure_dyad"), **estimate,
                        "interpretation": "same graphs/truth; exploratory code-and-budget continuation, not independent validation"})
    return paired, pairing


def _figure_provenance(result, extra=None):
    return {"run_id": result["manifest"]["run_id"], "source": result["source"],
            "analysis_script_sha256": sha256_file(Path(__file__)),
            "statistical_unit": "independent_network_with_within_network_seed_average",
            **(extra or {})}


def dual_scope_plot(frame, output, *, x, title, ylabel, methods=None, categories=None,
                    bounded=False, provenance=None):
    """Plot actual summary points; undefined/failed cells never become zero."""
    import matplotlib.pyplot as plt
    if frame.empty:
        return None
    methods = methods or sorted(frame.method.unique())
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#000000", "#E69F00", "#56B4E9", "#8A3B00"]
    markers = ["o", "s", "^", "D", "v", "x", "P", "+"]
    with _style():
        fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.1), layout="constrained", sharey=True)
        for ax, scope, heading in zip(axes, SCOPES, ("All completed scores", "Quality-accepted subset")):
            scope_frame = frame[frame.scope == scope]
            any_value = False
            for index, method in enumerate(methods):
                selected = scope_frame[scope_frame.method == method].copy()
                if selected.empty:
                    continue
                if categories is None:
                    selected = selected.sort_values(x)
                    positions = selected[x].to_numpy(dtype=float)
                else:
                    selected = selected.set_index(x).reindex(categories).reset_index()
                    positions = np.arange(len(categories), dtype=float)
                values = pd.to_numeric(selected["value"], errors="coerce").to_numpy(dtype=float)
                any_value |= np.isfinite(values).any()
                color = colors[index % len(colors)]
                ax.plot(positions, values, color=color, marker=markers[index % len(markers)],
                        linestyle=["-", "--", ":", "-."][index % 4] if categories is None else "none",
                        label=method, markersize=4)
                low = pd.to_numeric(selected["ci95_low"], errors="coerce").to_numpy(dtype=float)
                high = pd.to_numeric(selected["ci95_high"], errors="coerce").to_numpy(dtype=float)
                valid = np.isfinite(values) & np.isfinite(low) & np.isfinite(high)
                if valid.any():
                    ax.vlines(positions[valid], low[valid], high[valid], color=color, linewidth=1)
            if not any_value:
                ax.text(.5, .5, "NA: no defined scores in this scope", transform=ax.transAxes,
                        ha="center", va="center", color="#666666")
            if categories is not None:
                ax.set_xticks(range(len(categories)), categories, rotation=25, ha="right")
            else:
                ax.set_xticks(sorted(frame[x].dropna().unique()))
            ax.set(title=heading, xlabel=x.replace("_", " "), ylabel=ylabel)
            ax.set_ylim(-.025 if bounded else 0, 1.025 if bounded else None)
        axes[1].legend(fontsize=6.8, loc="center left", bbox_to_anchor=(1.02, .5))
        fig.suptitle(title, fontsize=11)
        caption = ("Actual authorized continuation data. Left retains every completed result, including declared sampling/fit warnings; "
                   "right uses status=ok and quality_status=no_warning on its own stated subset. Source rows retain contributing/defined "
                   "network counts. 95% intervals, where defined, resample independent networks (2000 percentile resamples); normalized "
                   "risk uses ratio-of-sums. NA is left blank, not replaced by zero. Quality selection can alter difficulty. "
                   "Connecting lines on the two-point heterogeneity grid are visual guides only; categorical settings use unconnected points. "
                   "This is exploratory continuation, not a new independent confirmation set or a claim that the original gate passed.")
        return _export(fig, output, frame, caption, provenance or {}, overwrite=True)


def efficiency_plot(result, output):
    import matplotlib.pyplot as plt
    config = result["config"]; rows = result["executions"]
    table = []
    for n in config["n"]:
        for method in config["methods"]:
            selected = [r for r in rows if r.get("n") == n and r["method"] == method]
            completed = [r for r in selected if r.get("status") == "ok"]
            planned = int(config["repetitions"]) * int(config.get("method_repetitions", 1))
            times = [r["wall_seconds"] for r in completed if r.get("wall_seconds") is not None]
            memories = [r["peak_rss_bytes"] / 2**30 for r in completed if r.get("peak_rss_bytes") is not None]
            table.append({"n": n, "method": method, "planned_executions": planned,
                "recorded_attempts": len(selected), "completed_executions": len(completed),
                "completion_rate": len(completed) / planned if planned else None,
                "quality_rate": sum(r.get("quality_status") == "no_warning" for r in completed) / planned if planned else None,
                "status_counts": dict(Counter(r.get("status") for r in selected)),
                "median_wall_seconds": float(np.median(times)) if times else None,
                "minimum_wall_seconds": min(times) if times else None, "maximum_wall_seconds": max(times) if times else None,
                "median_peak_rss_gib": float(np.median(memories)) if memories else None,
                "minimum_peak_rss_gib": min(memories) if memories else None, "maximum_peak_rss_gib": max(memories) if memories else None,
                "memory_scopes": sorted({str(r.get("memory_scope")) for r in completed}),
                "timed_out": sum(r.get("status") == "timeout" for r in selected),
                "resource_skipped": sum(r.get("status") == "skipped" for r in selected)})
    frame = pd.DataFrame(table)
    with _style():
        fig, axes = plt.subplots(1, 3, figsize=(13.7, 4.6), layout="constrained")
        colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#000000"]
        for i, method in enumerate(config["methods"]):
            subset = frame[frame.method == method].sort_values("n")
            color = colors[i % len(colors)]; marker = ["o", "s", "^", "D", "v"][i % 5]
            for ax, metric, low, high in (
                (axes[0], "median_wall_seconds", "minimum_wall_seconds", "maximum_wall_seconds"),
                (axes[1], "median_peak_rss_gib", "minimum_peak_rss_gib", "maximum_peak_rss_gib")):
                values = pd.to_numeric(subset[metric], errors="coerce").to_numpy(float)
                lo = pd.to_numeric(subset[low], errors="coerce").to_numpy(float)
                hi = pd.to_numeric(subset[high], errors="coerce").to_numpy(float)
                ax.plot(subset.n, values, marker=marker, color=color, label=method)
                valid = np.isfinite(values) & (values > 0)
                ax.vlines(subset.n.to_numpy()[valid], lo[valid], hi[valid], color=color)
            axes[2].plot(subset.n, subset.completion_rate, marker=marker, color=color, label=method)
            axes[2].plot(subset.n, subset.quality_rate, marker=marker, markerfacecolor="none", linestyle="--", color=color)
            for r in rows:
                if r["method"] == method and r.get("status") == "timeout" and r.get("wall_seconds", 0) > 0:
                    axes[0].scatter([r["n"]], [r["wall_seconds"]], marker="^", facecolors="none", edgecolors=color, s=38)
        for ax in axes:
            ax.set_xscale("log"); ax.set_xticks(config["n"], [str(n) for n in config["n"]]); ax.set_xlabel("Nodes n (log scale)")
        axes[0].set_yscale("log"); axes[0].set_ylabel("Wall seconds (log scale)")
        axes[1].set_yscale("log"); axes[1].set_ylabel("Sampled peak RSS GiB (log scale)")
        axes[2].set(ylabel="Planned-execution fraction", ylim=(0, 1.03), title="Solid: completed; dashed: quality accepted")
        axes[2].legend(fontsize=6.5, loc="lower left")
        fig.suptitle("Actual efficiency coverage: three network replicates per n", fontsize=11)
        caption = ("Actual three-replicate efficiency run. Timing/memory points are completed-run medians; vertical ranges show min/max, "
                   "not inferential CIs. Open triangles indicate censored timeouts, not successful completion times. Resource skips remain "
                   "in planned execution-rate denominators and have no zero-imputed runtime/memory. Solid versus dashed rates distinguish "
                   "completion from engineering quality. In-process RSS includes existing allocator/cache; external KL-MDL reports its child "
                   "peak, so scopes differ and this is not an allocation-only cross-method space ranking. No asymptotic complexity is inferred.")
        return _export(fig, output, frame, caption, _figure_provenance(result, {"statistics": "median_and_range_descriptive"}), overwrite=True)


def plot_completed(completed, output):
    outputs = []
    plot_dir = output / "figures"; plot_dir.mkdir(parents=True, exist_ok=True)
    for result in completed:
        config = result["config"]; run_id = result["manifest"]["run_id"]
        slug = run_id.replace("/", "__")
        frame = pd.DataFrame([r for r in result["summary"] if r["is_primary"]])
        if frame.empty:
            continue
        if config["experiment"] == "e2":
            for metric in ("f1_3", "recall_3", "normalized_risk_3"):
                outputs.append(dual_scope_plot(frame[frame.metric == metric], plot_dir / f"{slug}__stress__{metric}",
                    x="stress_kind", categories=["S1", "S2", "S3", "S4"], title=f"Non-independent n=100 stress continuation; {metric}",
                    ylabel=metric, methods=config["methods"], bounded=metric != "normalized_risk_3", provenance=_figure_provenance(result)))
        elif config["experiment"] == "e6":
            outputs.append(efficiency_plot(result, plot_dir / (slug + "__efficiency")))
        elif config["experiment"] == "e3" and config.get("background_kind", "degree") == "degree":
            methods = [m for m in config["methods"] if m != "klmdl"]
            for n in config["n"]:
                for pure in config["pure_dyad"]:
                    subset = frame[(frame.n == n) & (frame.pure_dyad == pure)]
                    for metric in (["fp_3"] if pure else ["f1_3", "ap_3", "recall_3"]):
                        selected = subset[subset.metric == metric]
                        outputs.append(dual_scope_plot(selected, plot_dir / f"{slug}__n{n}__pure{int(pure)}__{metric}",
                            x="sigma_u", title=f"E3 continuation n={n}; {'pure dyads' if pure else 'positive control'}; {metric}",
                            ylabel=metric, methods=methods, bounded=metric != "fp_3", provenance=_figure_provenance(result)))
        elif config["experiment"] == "e4" and config.get("condition_mode") == "noise":
            channels = [f"s={d['sensitivity']}, r={d['noise_ratio']}" for d in config["noise_conditions"]]
            frame["channel"] = [f"s={s}, r={r}" for s, r in zip(frame.sensitivity, frame.noise_ratio)]
            for n in config["n"]:
                for metric in ("candidate_recall_3", "normalized_risk_3", "f1_3"):
                    subset = frame[(frame.n == n) & (frame.metric == metric)]
                    outputs.append(dual_scope_plot(subset, plot_dir / f"{slug}__n{n}__noise__{metric}",
                        x="channel", categories=channels, title=f"Noise continuation n={n}; {metric}; same base H across channels",
                        ylabel=metric, methods=config["methods"], bounded=metric != "normalized_risk_3",
                        provenance=_figure_provenance(result, {"cross_channel_unit": "base_instance_id", "common_random_numbers": True})))
        elif config["experiment"] == "e4" and config.get("condition_mode") == "ablation":
            # Each variant is categorical, not a parameter-search winner.
            short = {"fixed_multistart": "fixed multi", "learn_pi_strength0p1": "learn pi x0.1",
                     "learn_pi_strength1": "learn pi x1", "learn_pi_strength10": "learn pi x10",
                     "fixed_init_no_high": "init no_high", "fixed_init_greedy": "init greedy", "fixed_init_prior": "init prior"}
            frame["declared_method_alias"] = frame.method
            frame["variant"] = frame.method.map(lambda m: short.get(m.removeprefix("estimated_degree_block_"), m))
            variants = [short.get(m.removeprefix("estimated_degree_block_"), m) for m in config["methods"]]
            frame["method"] = "declared variant"
            for pure in config["pure_dyad"]:
                for metric in (["fp_3"] if pure else ["f1_3", "ap_3", "recall_3"]):
                    subset = frame[(frame.pure_dyad == pure) & (frame.metric == metric)]
                    outputs.append(dual_scope_plot(subset, plot_dir / f"{slug}__ablation__pure{int(pure)}__{metric}",
                        x="variant", categories=variants, title=f"Predeclared ablation; {'pure dyads' if pure else 'positive'}; {metric}",
                        ylabel=metric, bounded=metric != "fp_3", provenance=_figure_provenance(result)))
    return [files for files in outputs if files is not None]


def community_strata(completed, root, output):
    """Use true communities only here, downstream of every reconstruction."""
    raw, summary, paired, figures = [], [], [], []
    for result in completed:
        config = result["config"]
        if config["experiment"] != "e3" or config.get("background_kind") not in {"block", "degree_block"}:
            continue
        run_id = result["manifest"]["run_id"]; directory = root / "runs" / run_id
        contexts = {}
        group_rows = defaultdict(list)
        for record in result["flat"]:
            if record["decision"] != record["primary_decision"] or record.get("status") != "ok":
                continue
            identity = record["instance_id"]; case = directory / "instances" / identity
            if identity not in contexts:
                truth_file = json.loads((case / "truth.json").read_text())
                labels = truth_file.get("metadata", {}).get("latent", {}).get("communities")
                graph = load_graph(case / "graph.json")
                if labels is None or len(labels) != graph.n:
                    raise ValueError("Community extension lacks evaluation-only true labels")
                def kind(edge):
                    return {1: "within", 2: "mixed", 3: "cross"}[len({labels[v] for v in edge})]
                truth = {tuple(e) for e in truth_file["hyperedges"] if len(e) == 3}
                index = enumerate_candidates(graph, 3, 100000)
                if index.truncated:
                    raise ValueError("Shared community evaluation universe was truncated")
                groups = Counter(labels); sizes = list(groups.values())
                within = sum(int(size * (size - 1) * (size - 2) // 6) for size in sizes)
                cross = sum(a * b * c for a, b, c in combinations(sizes, 3))
                total = graph.n * (graph.n - 1) * (graph.n - 2) // 6
                contexts[identity] = {"labels": labels, "truth": truth, "feasible": set(index.candidates),
                                      "full_sizes": {"within": within, "cross": cross, "mixed": total - within - cross}}
            context = contexts[identity]; labels = context["labels"]
            def kind(edge):
                return {1: "within", 2: "mixed", 3: "cross"}[len({labels[v] for v in edge})]
            method_path = case / record["method"] / str(record["method_seed"])
            predicted = {tuple(e) for e in json.loads((method_path / f"predicted_hyperedges_{record['decision']}.json").read_text())["hyperedges"] if len(e) == 3}
            score_path = method_path / "posterior_scores.jsonl"
            score_map = None
            if record.get("scores_available_3") and score_path.exists():
                saved = [json.loads(line) for line in score_path.read_text().splitlines()]
                if float(saved[0]["default_score"]) != 0:
                    raise ValueError("Community score evaluation expects the declared zero default")
                score_map = {tuple(item["edge"]): float(item["probability"]) for item in saved[1:] if len(item["edge"]) == 3}
            support_path = method_path / "candidate_universe.json"
            support = None
            if support_path.exists():
                support = {tuple(e) for e in json.loads(support_path.read_text())["edges"] if len(e) == 3}
            for edge_type in ("within", "mixed", "cross"):
                actual = {e for e in context["truth"] if kind(e) == edge_type}
                prediction = {e for e in predicted if kind(e) == edge_type}
                tp, fp, fn = len(actual & prediction), len(prediction - actual), len(actual - prediction)
                for universe in ("full", "feasible"):
                    allowed = {e for e in context["feasible"] if kind(e) == edge_type}
                    size = context["full_sizes"][edge_type] if universe == "full" else len(allowed)
                    positive = actual if universe == "full" else actual & allowed
                    row = {"run_id": run_id, "condition_id": record["condition_id"], "instance_id": identity,
                        "method": record["method"], "decision": record["decision"], "method_seed": record["method_seed"],
                        "status": record["status"], "quality_status": record.get("quality_status"), "has_metrics": True,
                        "sampling_quality": record.get("sampling_quality"), "edge_type": edge_type, "universe": universe,
                        "n": record["n"], "pure_dyad": record.get("pure_dyad"), "sigma_u": record.get("sigma_u"),
                        "tp_3": tp, "fp_3": fp, "fn_3": fn, "true_count_3": len(actual), "predicted_count_3": len(prediction),
                        "f1_3": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
                        "recall_3": tp / len(actual) if actual else None,
                        "precision_3": tp / len(prediction) if prediction else None,
                        "universe_size": size, "positive_count_in_universe": len(positive),
                        "candidate_recall_3": len(actual & support) / len(actual) if support is not None and actual else None,
                        "candidate_recall_source": "method_candidates" if support is not None else "not_provided",
                        "ap_3": None, "brier_3": None, "nll_3": None,
                        "community_labels_used_only_for_evaluation": True}
                    if score_map is not None:
                        scores = {e: p for e, p in score_map.items() if kind(e) == edge_type and (universe == "full" or e in allowed)}
                        explicit = set(scores) | positive
                        metrics = probability_metrics([int(e in positive) for e in explicit],
                            [scores.get(e, 0.0) for e in explicit], implicit_negatives=size - len(explicit))
                        row.update({f"{metric}_3": metrics[metric] for metric in ("ap", "brier", "nll")})
                        row["unscored_positive_count"] = len(positive - set(scores))
                        row["zero_one_reverse_errors_3"] = metrics["zero_one_reverse_errors"]
                        row["nll_is_theoretically_infinite_3"] = metrics["nll_is_theoretically_infinite"]
                    raw.append(row)
                    group_rows[(record["condition_id"], record["method"], edge_type, universe)].append(row)
        network_groups = {}
        for (condition, method, edge_type, universe), rows in group_rows.items():
            for scope in SCOPES:
                averaged = network_average(rows, scope)
                network_groups[(condition, method, edge_type, universe, scope)] = averaged
                for metric in ("f1_3", "ap_3", "recall_3", "precision_3", "fp_3", "brier_3", "nll_3", "normalized_risk_3"):
                    context = [run_id, condition, method, edge_type, universe, metric]
                    estimate = ratio_risk(averaged, 3, context) if metric == "normalized_risk_3" else bootstrap_scalar(
                        [r.get(metric) for r in averaged.values()], list(averaged), context)
                    summary.append({"run_id": run_id, "condition_id": condition, "method": method,
                        "scope": scope, "edge_type": edge_type, "universe": universe, "metric": metric,
                        "n_networks_available": len(averaged), "n": rows[0]["n"], "pure_dyad": rows[0]["pure_dyad"], **estimate})
        for condition in sorted({key[0] for key in group_rows}):
            for left, right, purpose in comparisons(config):
                for edge_type in ("within", "mixed", "cross"):
                    for universe in ("full", "feasible"):
                        for scope in SCOPES:
                            l = network_groups.get((condition, left, edge_type, universe, scope), {})
                            r = network_groups.get((condition, right, edge_type, universe, scope), {})
                            for metric in ("f1_3", "ap_3", "recall_3", "fp_3", "normalized_risk_3"):
                                estimate = paired_result(l, r, metric, [run_id, condition, left, right, edge_type, universe, metric])
                                paired.append({"run_id": run_id, "condition_id": condition, "left": left, "right": right,
                                    "purpose": purpose, "edge_type": edge_type, "universe": universe, "scope": scope,
                                    "metric": metric, **estimate})
        frame = pd.DataFrame([r for r in summary if r["run_id"] == run_id])
        methods = [method for method in config["methods"] if method != "klmdl"]
        slug = run_id.replace("/", "__")
        for pure in config["pure_dyad"]:
            for metric, universe in ([("fp_3", "full")] if pure else [("f1_3", "full"), ("ap_3", "feasible")]):
                selected = frame[(frame.pure_dyad == pure) & (frame.metric == metric) & (frame.universe == universe)]
                files = dual_scope_plot(selected, output / "figures" / f"{slug}__community__pure{int(pure)}__{metric}",
                    x="edge_type", categories=["within", "mixed", "cross"], methods=methods,
                    title=f"Community extension K=4, gamma=2, n=100; {metric} ({universe})",
                    ylabel=metric, bounded=metric != "fp_3",
                    provenance=_figure_provenance(result, {"true_communities": "evaluation_only", "single_setting_extension": True}))
                if files:
                    figures.append(files)
    pd.DataFrame(raw).to_csv(output / "community_network_strata.csv", index=False)
    pd.DataFrame(summary).to_csv(output / "community_metric_summary.csv", index=False)
    pd.DataFrame(paired).to_csv(output / "community_paired_differences.csv", index=False)
    return figures


def _display_estimate(row):
    value = row.get("value")
    if value is None or not np.isfinite(value):
        return "NA"
    low, high = row.get("ci95_low"), row.get("ci95_high")
    text = f"{value:.3f}"
    if low is not None and high is not None and np.isfinite(low) and np.isfinite(high):
        text += f" [{low:.3f},{high:.3f}]"
    return text + f" (n={row.get('n_defined', 0)})"


def write_report(completed, results, output, old_pairing, figures):
    planned = sum(r["planned_executions"] for result in completed for r in result["coverage"])
    finished = sum(r["completed_executions"] for result in completed for r in result["coverage"])
    quality = sum(r["quality_accepted_executions"] for result in completed for r in result["coverage"])
    lines = ["# IHR continuation：实际运行与证据汇总", "",
        "本报告仅汇总具有完整run_manifest的用户授权探索性continuation。旧Oracle No-go保持原状，",
        "没有把授权继续工作解释为原门槛通过。尚未完成的run不从partial记录生成最终数值。", "",
        f"当前纳入{len(completed)}个完整run：计划方法执行{planned}，已完成返回指标{finished}，工程质量接受{quality}。",
        "方法完成率与质量接受率分开；计划网络/观测实例不等于相互独立的超图数。", "",
        "本轮默认主模型是预先固定公共pi、0.5主决策的estimated_degree_block及其同参数M4对照；",
        "learn-pi/强度/单初始化属于并列探索配置，不根据这些测试成绩替换默认主结果。",
        "所有结果仍是用户授权后的探索性继续，不能改称原门槛通过后的独立确认实验。", "",
        "## 运行与质量覆盖", "", "|run|方法|计划/记录|完成/质量接受|状态计数|",
        "|---|---|---:|---:|---|"]
    for result in completed:
        for row in result["coverage"]:
            lines.append(f"|{row['run_id']}|{row['method']}|{row['planned_executions']}/{row['recorded_attempts']}|"
                         f"{row['completed_executions']}/{row['quality_accepted_executions']}|{json.dumps(row['status_counts'], ensure_ascii=False)}|")
    pending = [r["pending"] for r in results if "pending" in r]
    if pending:
        pending_calls = sum(r.get("planned_method_executions", 0) for r in pending)
        lines += ["", f"另有{pending_calls}次已声明方法执行所在的run尚未完成/启动：" + ", ".join(r["directory"] for r in pending) + "。本次是checkpoint，不能描述为全部continuation已结束。"]
    lines += ["", "## 预声明的主要配对差值", "",
        "下表方向为left−right，按同一网络配对；CI为2000次网络级percentile bootstrap。",
        "正对照列F1₃，纯二元列FP₃。所有AP、recall、风险及质量范围见paired_differences.csv。",
        "quality范围使用两方法均符合质量规则的交集，不能与另一方法全体样本混比；筛选后可能更容易。", "",
        "|run/条件|范围|left − right|指标|差值 [95%CI] (有定义配对n)|",
        "|---|---|---|---|---|"]
    for result in completed:
        config = result["config"]
        if config["experiment"] not in {"e2", "e3", "e4"}:
            continue
        for row in result["paired"]:
            if row.get("purpose") == "noise_minus_clean_same_base_H":
                continue
            metric = "fp_3" if row.get("pure_dyad") else "f1_3"
            if row["metric"] != metric:
                continue
            condition = f"n={row.get('n')},sigma={row.get('sigma_u')},pure={row.get('pure_dyad')}"
            if row.get("stress_kind"):
                condition = f"n={row.get('n')},stress={row.get('stress_kind')}"
            if row.get("sensitivity") is not None:
                condition += f",s={row.get('sensitivity')},ratio={row.get('noise_ratio')}"
            lines.append(f"|{row['run_id']}: {condition}|{row['scope']}|{row.get('left')} − {row.get('right')}|"
                         f"{row['metric']}|{_display_estimate(row)}|")
    for result in completed:
        config = result["config"]
        def pick(condition, method, metric, scope="all_completed"):
            return next((r for r in result["summary"] if r["condition_id"] == condition and r["method"] == method
                         and r["metric"] == metric and r["scope"] == scope and r["is_primary"]), {})
        if config["experiment"] == "e2":
            lines += ["", "## 已完成非同源压力：均匀、联合背景与共享local", "",
                "每类10张n100受控网络，M2=100/M3=30；超边不满足S0独立生成，不套用S0风险界。",
                "下表使用全体完成结果，Q另列，分阶风险是实际ratio-of-sums。", "",
                "|stress|方法|N/Q|F1₃|recall₃|R₃|R₂|AP₃|", "|---|---|---:|---|---|---|---|---|"]
            for condition in sorted({r["condition_id"] for r in result["flat"]}):
                first = next(r for r in result["flat"] if r["condition_id"] == condition)
                for method in config["methods"]:
                    f1 = pick(condition, method, "f1_3"); q = pick(condition, method, "f1_3", "quality_no_warning")
                    lines.append(f"|{first['stress_kind']}|{method}|{f1.get('n_networks_available',0)}/{q.get('n_networks_available',0)}|"
                        f"{_display_estimate(f1)}|{_display_estimate(pick(condition,method,'recall_3'))}|"
                        f"{_display_estimate(pick(condition,method,'normalized_risk_3'))}|"
                        f"{_display_estimate(pick(condition,method,'normalized_risk_2'))}|{_display_estimate(pick(condition,method,'ap_3'))}|")
            lines += ["", "复杂背景可能将高阶投影吸收到二元解释中；这些负结果不能被旧固定参数Oracle表现替代。",
                "M4/M5参数相同但集合与排序目标不同，AP略好不自动意味着0.5决策的F1/recall更好。"]
        if config["experiment"] == "e4" and config.get("condition_mode") == "ablation":
            lines += ["", "## 已完成消融：恢复、误报与实际pi", "",
                "下表保留所有完成运行。pi区间是各网络最终拟合值的min/max，不是后验可信区间。",
                "FP减少需要与正对照recall/AP一起解释；学习pi收缩到数值下界后的空预测不单独视为胜利。", "",
                "|pure|variant|N/Q|F1₃|AP₃|recall₃|mean FP₃|final pi₃均值 [min,max]|",
                "|---|---|---:|---|---|---|---|---|"]
            for condition in sorted({r["condition_id"] for r in result["flat"]}):
                first = next(r for r in result["flat"] if r["condition_id"] == condition)
                for method in config["methods"]:
                    f1 = pick(condition, method, "f1_3"); ap = pick(condition, method, "ap_3")
                    recall = pick(condition, method, "recall_3"); fp = pick(condition, method, "fp_3")
                    pi = pick(condition, method, "final_pi_3"); q = pick(condition, method, "f1_3", "quality_no_warning")
                    pi_text = "NA" if pi.get("value") is None else f"{pi['value']:.3g} [{pi['minimum']:.3g},{pi['maximum']:.3g}]"
                    lines.append(f"|{first.get('pure_dyad')}|{method.removeprefix('estimated_degree_block_')}|"
                        f"{f1.get('n_networks_available',0)}/{q.get('n_networks_available',0)}|{_display_estimate(f1)}|"
                        f"{_display_estimate(ap)}|{_display_estimate(recall)}|{_display_estimate(fp)}|{pi_text}|")
            fixed = [m for m in config["methods"] if "fixed_" in m]
            for condition in sorted({r["condition_id"] for r in result["flat"]}):
                first = next(r for r in result["flat"] if r["condition_id"] == condition)
                if first.get("pure_dyad"):
                    continue
                f1_values = [pick(condition, method, "f1_3").get("value") for method in fixed]
                recalls = [pick(condition, method, "recall_3").get("value") for method in fixed]
                if len(fixed) >= 2 and all(value is not None for value in f1_values + recalls) and np.allclose(f1_values, f1_values[0], atol=1e-12) and np.allclose(recalls, recalls[0], atol=1e-12):
                    lines += ["", f"本条件固定pi的多初始化与三个单初始化平均F1₃均为{f1_values[0]:.3f}，recall₃均为{recalls[0]:.3f}。",
                        "AP可有小的采样差异。这说明本次固定pi工作点的集合表现没有因更多初始化改善，",
                        "不证明后验唯一、所有初始化均达全局最优或其他数据上初始化无关。"]
        if config["experiment"] == "e4" and config.get("condition_mode") == "noise":
            lines += ["", "## 已完成噪声：候选可达性与实际风险", "",
                "枚举更多候选不等于恢复更多真边。下表为所有完成网络，soft与hard比较具有相同额外rho/pi信息，",
                "soft还使用已知s/f；跨通道数据共用H。候选召回基于真实枚举支持，未用非零score键替代。", "",
                "|n|s/ratio|方法|N/Q|candidate recall₃|R₃归一化|F1₃|",
                "|---:|---|---|---:|---|---|---|"]
            for condition in sorted({r["condition_id"] for r in result["flat"]}):
                first = next(r for r in result["flat"] if r["condition_id"] == condition)
                for method in [m for m in config["methods"] if m.startswith("oracle_")]:
                    f1 = pick(condition, method, "f1_3"); q = pick(condition, method, "f1_3", "quality_no_warning")
                    lines.append(f"|{first.get('n')}|{first.get('sensitivity')}/{first.get('noise_ratio')}|{method}|"
                        f"{f1.get('n_networks_available',0)}/{q.get('n_networks_available',0)}|"
                        f"{_display_estimate(pick(condition,method,'candidate_recall_3'))}|"
                        f"{_display_estimate(pick(condition,method,'normalized_risk_3'))}|{_display_estimate(f1)}|")
        if config["experiment"] == "e6":
            lines += ["", "## 已完成规模运行：实际时间与覆盖", "",
                "下表每规模计划3个网络；完成时间为实际wall秒中位数[min,max]，没有用跳过/超时补0。",
                "预flight是分配前的估计内存保护，不是一次实际OOM；它也不是强制运行期RSS上限。", "",
                "|n|方法|计划/完成/Q|实际完成wall秒|状态|", "|---:|---|---:|---|---|"]
            for n in config["n"]:
                for method in config["methods"]:
                    observed = [r for r in result["executions"] if r.get("n") == n and r["method"] == method]
                    ok = [r for r in observed if r.get("status") == "ok"]
                    times = [r["wall_seconds"] for r in ok if r.get("wall_seconds") is not None]
                    duration = f"{np.median(times):.3f} [{min(times):.3f},{max(times):.3f}]" if times else "NA"
                    q = sum(r.get("quality_status") == "no_warning" for r in ok)
                    lines.append(f"|{n}|{method}|{config['repetitions']}/{len(ok)}/{q}|{duration}|{dict(Counter(r.get('status') for r in observed))}|")
    matched = [r for r in old_pairing if r.get("canonical_truth_matches")]
    unique = {(r["new_run_id"], r["instance_id"]) for r in matched}
    mismatches = [r for r in old_pairing if "canonical_truth_matches" in r and not r["canonical_truth_matches"]]
    lines += ["", "## 同图继续与共享拟合核查", "",
        f"与旧E3匹配的图/规范化真值检查行{len(matched)}，对应{len(unique)}个新run–网络组合；不一致{len(mismatches)}行。",
        "社区扩展使用新的背景机制，不列入旧node-only batch复用检查。新旧比较只在G与H均相同的网络上进行，",
        "仍属于代码/预算变化后的探索性计算比较，不是新的独立holdout，也不能把全部变化单独归于链长度。"]
    fit_rows = [r for result in completed for r in result["shared_fit"]]
    usable_fit = [r for r in fit_rows if r.get("status") == "ok"]
    lines += [f"M4共享拟合成功返回{len(usable_fit)}行，其中参数hash一致{sum(r['same_parameter_hash'] for r in usable_fit)}行。",
        "共享fit来源、rho/pi参数hash、借用耗时和增量local耗时见shared_fit_audit.csv。",
        "共享成本加增量是成本记账，不是实测独立重跑延迟；不能把借用拟合当作从头免费估计。", "",
        "## 噪声、消融与资源解释", "",
        "噪声四个通道共享基础H与pair-uniform流，跨通道差值按base_instance_id配对。",
        "候选召回仅对提供实际method_candidates的算法显示；外部算法未公开枚举支持时，旧兼容字段另存legacy，不能假称其真实候选召回。",
        "零Monte Carlo频率候选仍属于已枚举支持；遗漏的真实超边在full指标中保留FN与default0概率损失。",
        "软噪声结果包含已知rho/pi/s/f的Oracle额外信息，不能与graph-only方法混写为公平SOTA排名。", "",
        "七个消融版本按预声明并列报告，没有用测试F1选择先验或初始化。质量范围中的NA",
        "可能来自outer MCEM未达到工程停止规则，不因最终采样无警告就改写为拟合收敛。", "",
        "E6每规模只有3网络，图中时间/内存为完成运行的中位数及min/max，非推断CI。",
        "resource skip与timeout留在计划分母；没有把跳过规模画成0秒或把时间上限当成功完成时间。",
        "in-process RSS与KL-MDL child RSS的范围不同，不据此宣称严格的分配内存排名或渐近复杂度。",
        "candidate_enumeration/terms_setup/inference字段属于最终posterior，不能堆叠成MCEM全部E-step的wall；",
        "整方法比较使用wall_seconds，background_fit.wall_seconds另列，observed候选预枚举也另有记录。", "",
        "## 社区与真实数据", "",
        "社区扩展只有n100、sigma1、K4、gamma2一个设置；真实g只在评价端用于within(1社区)、mixed(2社区)、cross(3社区)。",
        "community_network_strata.csv保留实际TP/FP/FN与full/feasible宇宙数量，community_metric_summary.csv及paired表以网络为单位。",
        "不能把稀少的within正例或单一gamma设置外推为完整社区恢复结论。", "",
        "E5窗口按各数据集逐项给描述性结果，三算法种子先在同一图内汇总。",
        "同来源窗口共享节点/事件形成相关性，未把6窗口或18次算法随机性当独立网络bootstrap。",
        "详细数据语义和窗口审查应结合e5_real_report，真实共同事件不自动代表不可约物理多体作用。", "",
        "## 可复查文件", "",
        "- execution_coverage.csv / execution_records.csv：计划分母、失败/跳过、实际计时与质量。",
        "- primary_metric_summary.csv / metric_summary.csv：主决策及全部决策，分all/quality范围。",
        "- paired_differences.csv：预声明配对、定义数量、派生bootstrap种子与CI。",
        "- old_e3_graph_truth_pairing.csv / old_e3_paired_comparisons.csv：旧batch同图同真值核查。",
        "- shared_fit_audit.csv：M4/M5参数与成本审计。",
        "- community_*：社区类别源计数与网络级结果。",
        f"- figure_index.json：{len(figures)}张实际图的PNG/PDF、源CSV、caption与manifest。", "",
        "本轮结论应按恢复、误报、排序/校准、计算质量和覆盖分别解释；有限实验不证明完整阈值、混合保证或原创性。"]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def portable_figure_index(figures, root):
    normalized = []
    for files in figures:
        path = Path(files["manifest.json"])
        manifest = json.loads(path.read_text())
        for item in manifest.get("files", {}).values():
            target = Path(item["path"])
            if target.is_absolute() and target.is_relative_to(root):
                item["path"] = str(target.relative_to(root))
        path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        normalized.append({key: str(Path(value).relative_to(root)) if Path(value).is_absolute() and Path(value).is_relative_to(root)
                           else value for key, value in files.items()})
    return normalized


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT)
    parser.add_argument("--runs", nargs="*", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    root = args.root.resolve(); output = args.output or root / "reports/continuation_analysis"
    output.mkdir(parents=True, exist_ok=True)
    directories = args.runs or [path.parent for path in sorted((root / "runs").rglob("config.json"))
                               if json.loads(path.read_text()).get("exploratory_continuation")]
    directories = [directory.resolve() for directory in directories]
    results = [analyze_run(directory, root) for directory in directories]
    if args.runs is None:
        # A declared configuration with no run directory is still planned work,
        # rather than a reason to silently reduce the coverage denominator.
        from ihr.experiments import specifications
        declared = list((root / "configs").glob("*continuation*.yaml")) + [root / "reports/e3_community_actual.yaml"]
        represented = {(json.loads((d / "config.json").read_text())["experiment"], d.parent.name) for d in directories}
        for path in declared:
            if not path.exists():
                continue
            cfg = yaml.safe_load(path.read_text())
            if not cfg.get("exploratory_continuation"):
                continue
            key = (cfg["experiment"], content_hash(cfg)[:16])
            if key not in represented:
                planned = len(list(specifications(cfg))) * int(cfg.get("repetitions", 1)) * len(cfg["methods"]) * int(cfg.get("method_repetitions", 1))
                results.append({"pending": {"directory": str(path.relative_to(root)), "status": "declared_not_started",
                                            "planned_method_executions": planned}})
    completed = [r for r in results if "manifest" in r]
    outputs = {"all_decision_records.csv": "flat", "metric_summary.csv": "summary",
               "network_means.csv": "networks", "paired_differences.csv": "paired", "execution_coverage.csv": "coverage",
               "execution_records.csv": "executions", "shared_fit_audit.csv": "shared_fit"}
    for filename, key in outputs.items():
        rows = [row for result in completed for row in result[key]]
        pd.DataFrame(rows).to_csv(output / filename, index=False)
    primary_summary = [r for result in completed for r in result["summary"] if r["is_primary"]]
    pd.DataFrame(primary_summary).to_csv(output / "primary_metric_summary.csv", index=False)
    old_paired, old_pairing = compare_old_e3(completed, root)
    pd.DataFrame(old_paired).to_csv(output / "old_e3_paired_comparisons.csv", index=False)
    pd.DataFrame(old_pairing).to_csv(output / "old_e3_graph_truth_pairing.csv", index=False)
    write_json(output / "analysis.json", {"created_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "scope": "authorized exploratory continuation; original No-go is retained",
        "sources": [r["source"] for r in completed], "pending_runs": [r["pending"] for r in results if "pending" in r],
        "bootstrap_resamples": RESAMPLES, "base_seed": BASE_SEED,
        "analysis_script_sha256": sha256_file(Path(__file__)),
        "old_e3_matched_graph_truth_rows": sum(bool(r.get("canonical_truth_matches")) for r in old_pairing),
        "quality_rule": "status=ok and quality_status=no_warning; all-completed results remain alongside",
        "real_and_efficiency_inference": "descriptive_only; no independent-window or n=3 precision claims"})
    figures = plot_completed(completed, output)
    figures += community_strata(completed, root, output)
    figures = portable_figure_index(figures, root)
    write_json(output / "figure_index.json", figures)
    write_report(completed, results, output, old_pairing, figures)
    text = ["# Continuation 实际分析", "", "原Oracle No-go保持原状；本文件只汇总已完成的用户授权探索性运行。", "",
            "## 运行覆盖", "", "|run|计划网络/观测|已生成|原始manifest状态|", "|---|---:|---:|---|"]
    for result in completed:
        m = result["manifest"]
        text.append(f"|{m['run_id']}|{m['planned_networks']}|{m['generated_networks']}|{m['status']}|")
    if not completed:
        text.append("尚无已完成的continuation运行；没有用部分记录生成最终结论。")
    text += ["", "## 读取结果", "", "`primary_metric_summary.csv`按原始完成/质量接受两种范围保存每条件主决策均值、CI、定义数量；",
             "`metric_summary.csv`保留全部决策。`paired_differences.csv`方向为left−right，",
             "固定的全局/局部对照、背景对照、消融和噪声配对均不按测试F1选优。",
             "`execution_coverage.csv`保留计划分母、资源跳过、超时、失败与未执行数量。", "",
             "多算法种子在网络内先平均；归一化风险采用ratio-of-sums。CI以独立网络为单位，",
             "噪声跨通道用base_instance_id配对，未把同一H的四张观测当作四个独立超图。",
             "本脚本不跨正/负控制组混合重采样；它们共享D。所有多比较均属exploratory。", "",
             "质量筛选可能改变网络难度。少于3个可比网络的非binomial结果只作描述，不用零宽CI宣称确定效果。",
             "E5真实数据窗口和E6三重复仅作描述；真实数据相关窗口/算法种子不被自动当作独立网络。", "",
             "旧E3和复用同图的continuation不是独立验证集。源码、采样预算或后端改变时，",
             "新旧差异不单独归因于某一因素。最终科学解释应结合图hash、共享拟合参数hash、",
             "实际采样/收敛诊断、full与共同候选宇宙，以及原始负结果。",
             "`old_e3_graph_truth_pairing.csv`逐项验证新旧图hash和规范化真实超边集合；",
             "`old_e3_paired_comparisons.csv`只比较两者均相同的网络，并将all/quality范围分开。"]
    (output / "README.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print(json.dumps({"completed_runs": len(completed), "pending_runs": len(results) - len(completed), "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
