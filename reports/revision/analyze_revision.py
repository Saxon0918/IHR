"""Read-only analysis of complete Phase A/B revision runs.

No inference, fitting, threshold choice, Gate C/D/E/F claim, or result mutation.
Undefined numbers, infinite errors, completion, and engineering quality have
separate denominators.  Every bootstrap resamples independent graph identities.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from itertools import combinations
from pathlib import Path
import platform
import sys
import yaml

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ihr.io import sha256_file, write_json, content_hash
from ihr.plotting import _style, _export

BASE_SEED = 2026120219
RESAMPLES = 2000
SCOPES = ("all_completed", "quality_no_warning")
PAIRS_R2 = (("PE07-U", "PE03-U"), ("PE07-U", "PE05"), ("PE07-U", "PE04"),
            ("PE05", "PE04"), ("PE06-U", "PE02-U"), ("PE07-D", "PE03-D"),
            ("PE07-D", "PE07-U"), ("PE07-D", "PE05"), ("PE06-D", "PE02-D"),
            ("PE07-D", "PE10-D"), ("PE00-D", "PE10-D"))
METRICS_R2 = ("estimated_kappa2", "kappa2_error", "absolute_kappa2_error", "estimated_kappa3",
    "kappa3_error", "kappa3_absolute_error", "kappa3_relative_error", "null_false_expected_triples",
    "mse_rho_all", "mse_rho_observed", "mse_rho_candidate", "mse_rho_true_triple",
    "logmae_rho_all", "logmae_rho_observed", "logmae_rho_candidate", "logmae_rho_true_triple",
    "runtime_seconds", "peak_rss_bytes")
METRICS_R1 = ("logmae_rho_all", "logmae_rho_candidate", "kappa3_error", "marginal_mae_from_reference",
    "tv_global_bound", "mean_component_bound", "candidate_weighted_component_bound", "ap_3", "f1_3", "recall_3", "fp_3", "any_fp_3",
    "brier_3_feasible", "nll_3_feasible", "clipped_nll_3_feasible", "pmax_below_half_fraction",
    "runtime_seconds", "peak_rss_bytes")
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#000000", "#8A6500", "#5B57A6", "#4A7272"]
MARKERS = ["o", "s", "^", "D", "v", "x", "P", "*"]


def seeded(context):
    value = json.dumps(context, sort_keys=True, ensure_ascii=False, default=str).encode()
    seed = int.from_bytes(hashlib.sha256(value).digest()[:4], "little") ^ BASE_SEED
    return np.random.default_rng(seed), seed


def scalar(value):
    return value is None or isinstance(value, (str, bool, int, float))


def num(value):
    if value is None or isinstance(value, bool): return None
    try: result = float(value)
    except (ValueError, TypeError): return None
    return None if np.isnan(result) else result


def metric_value(row, metric):
    """Restore extended-real metrics whose JSON scalar is intentionally null."""
    if metric.startswith("logmae_rho_"):
        subset = metric.removeprefix("logmae_rho_")
        if row.get(f"logmae_infinite_{subset}") is True:
            # A genuinely zero true rho makes the original relative-log
            # definition undefined; retain the conflict count independently.
            if row.get(f"zero_true_rho_{subset}", 0): return None
            return math.inf
    if metric == "nll_3_feasible" and row.get("nll_3_is_infinite") is True: return math.inf
    return num(row.get(metric))


def empirical_quantile(values, q):
    # Order-statistic quantiles work on extended reals without inf-inf
    # interpolation. The convention is recorded in the analysis manifest.
    values = np.sort(np.asarray(values, dtype=float))
    return float(values[min(len(values) - 1, max(0, math.ceil(q * len(values)) - 1))])


def extended_mean(values):
    values = np.asarray(values, dtype=float)
    if not len(values) or (np.isposinf(values).any() and np.isneginf(values).any()): return None
    return float(values.mean())


def summarize(values, ids, context, inferential=True, transform="mean"):
    used = [(identity, value) for identity, value in zip(ids, values) if value is not None and not np.isnan(value)]
    names = [r[0] for r in used]; a = np.asarray([r[1] for r in used], dtype=float)
    finite = a[np.isfinite(a)]
    value = extended_mean(a * a) if transform == "rmse" else extended_mean(a)
    if transform == "rmse" and value is not None: value = math.sqrt(value)
    result = {"value": value, "n_scope_rows": len(values), "n_defined": len(a),
        "n_undefined": len(values) - len(a), "n_finite": len(finite), "n_positive_infinite": int(np.isposinf(a).sum()),
        "n_negative_infinite": int(np.isneginf(a).sum()), "finite_subset_mean": float(finite.mean()) if len(finite) else None,
        "sd": float(a.std(ddof=1)) if len(a) > 1 and len(a) == len(finite) else None,
        "median": empirical_quantile(a, .5) if len(a) else None,
        "q05": empirical_quantile(a, .05) if len(a) else None, "q95": empirical_quantile(a, .95) if len(a) else None,
        "minimum": float(a.min()) if len(a) else None, "maximum": float(a.max()) if len(a) else None,
        "ci95_low": None, "ci95_high": None, "bootstrap_seed": None, "bootstrap_valid": 0,
        "ci_kind": "descriptive_only", "aggregation": transform}
    if inferential and len(a) >= 3:
        rng, seed = seeded([context, names]); samples = rng.integers(0, len(a), (RESAMPLES, len(a)))
        with np.errstate(invalid="ignore", over="ignore"):
            boot = np.mean(a[samples] ** 2, axis=1) ** .5 if transform == "rmse" else np.mean(a[samples], axis=1)
        valid = boot[~np.isnan(boot)]
        result.update(bootstrap_seed=seed, bootstrap_valid=len(valid),
            ci_kind="graph_percentile_bootstrap_extended_real" if len(valid) == RESAMPLES else "bootstrap_nonfinite_conflicts_no_complete_interval")
        if len(valid) == RESAMPLES:
            result.update(ci95_low=empirical_quantile(valid, .025), ci95_high=empirical_quantile(valid, .975))
    elif inferential:
        result["ci_kind"] = "fewer_than_three_graphs_descriptive_only"
    return result


def enhanced(row):
    r = dict(row)
    if metric_value(r, "kappa2_error") is not None: r["absolute_kappa2_error"] = abs(r["kappa2_error"])
    if r.get("kappa3", 0) > 0 and r.get("kappa3_error") is not None:
        r["kappa3_relative_error"] = r["kappa3_error"] / r["kappa3"]
    for metric in (*METRICS_R2, "nll_3_feasible"):
        value = metric_value(r, metric)
        if value is not None: r[metric] = value
    return r


def retained(row, scope):
    return row.get("status") == "ok" and (scope == "all_completed" or row.get("quality_status") == "no_warning")


def method_key(row, exp):
    return row.get("method_id") if exp in ("r2","r1_overlay") else row.get("condition_id") if exp == "r1" else row.get("comparison_id")


def read_sources(root, source_sha=None, splits=None, experiments=None):
    registry = root / "reports/revision/results_manifest.json"
    registered = json.loads(registry.read_text()).get("experiments", []) if registry.exists() else []
    runs, skipped = [], []
    paths = sorted((root / "revision_runs").glob("*/*/*/run_manifest.json"))
    for path in paths:
        manifest = json.loads(path.read_text()); directory = path.parent
        if manifest.get("status") not in ("completed", "completed_with_warnings"):
            skipped.append({"run_id": manifest.get("run_id"), "status": manifest.get("status")}); continue
        if source_sha and manifest.get("source_sha256") != source_sha:
            skipped.append({"run_id": manifest.get("run_id"), "status": manifest.get("status"), "reason": "other_source_version_not_aggregated"});continue
        if splits and manifest.get("split") not in splits:
            skipped.append({"run_id":manifest.get("run_id"),"status":manifest.get("status"),"reason":"other_split_not_requested"});continue
        if experiments and manifest.get("experiment") not in experiments:
            skipped.append({"run_id":manifest.get("run_id"),"status":manifest.get("status"),"reason":"other_experiment_not_requested"});continue
        cfgpath = directory / "config.json"
        config = json.loads(cfgpath.read_text())
        if content_hash(config) != manifest["config_hash"]: raise ValueError("Saved config hash mismatch")
        recordpath = directory / "records.json"
        rows = json.loads(recordpath.read_text()) if recordpath.exists() else []
        artifact_path = directory / "artifact_index.json"
        if sha256_file(artifact_path) != manifest["artifact_index_sha256"]: raise ValueError("Artifact-index hash mismatch")
        artifacts = json.loads(artifact_path.read_text())
        verified_bytes=0
        for relative,digest in artifacts.items():
            rel=Path(relative)
            if rel.is_absolute() or ".." in rel.parts:raise ValueError("Invalid artifact-index path")
            artifact=directory/rel
            if not artifact.is_file() or sha256_file(artifact)!=digest:
                raise ValueError(f"Frozen input artifact missing/changed: {artifact}")
            verified_bytes+=artifact.stat().st_size
        if recordpath.exists() and artifacts.get("records.json") != sha256_file(recordpath):
            raise ValueError("Records changed after run manifest")
        if len(rows) != manifest["records"]: raise ValueError(f"Record/manifest mismatch: {directory}")
        if not any(x.get("run_id") == manifest["run_id"] and x == manifest for x in registered):
            raise ValueError(f"Run not present identically in independent revision registry: {directory}")
        seen = set()
        for r in rows:
            if r.get("source_sha256") != manifest["source_sha256"]: raise ValueError("Mixed frozen source in one run")
            key = (r["instance_id"], method_key(r, config["experiment"]))
            if key in seen: raise ValueError(f"Duplicate graph/method record: {key}")
            seen.add(key)
        runs.append({"directory": directory, "manifest": manifest, "config": config,
            "rows": [enhanced({**r, "run_id": manifest["run_id"], "experiment": config["experiment"]}) for r in rows],
            "source": {"run_id": manifest["run_id"], "manifest_sha256": sha256_file(path),
                "config_sha256": sha256_file(cfgpath), "records_sha256": sha256_file(recordpath) if recordpath.exists() else None,
                "artifact_index_sha256": manifest.get("artifact_index_sha256"), "source_sha256": manifest["source_sha256"]}})
        runs[-1]["source"].update(artifact_files_verified=len(artifacts),artifact_bytes_verified=verified_bytes)
    return runs, skipped, registry


def declared_plans(root, runs):
    rows = []
    paths=list((root/"configs/revision").glob("*.yaml"))
    overlay=root/"reports/revision/r1_mcem_overlay.yaml"
    if overlay.exists():paths.append(overlay)
    for path in sorted(paths):
        config = yaml.safe_load(path.read_text()); digest = content_hash(config)
        matches = [r for r in runs if r["manifest"]["config_hash"] == digest]
        calls = sum(planned({"config": config}).values())
        rows.append({"configuration": str(path.relative_to(root)), "config_hash": digest,
            "experiment": config["experiment"], "split": config["split"], "planned_executions": calls,
            "status": "completed" if matches else "conditional_not_completed" if config.get("requires_gate_b_development_support") else "not_completed",
            "complete_matching_run_ids": json.dumps([r["manifest"]["run_id"] for r in matches]),
            "conditional_gate_b": bool(config.get("requires_gate_b_development_support"))})
    return rows


def planned(run):
    cfg = run["config"]; exp = cfg["experiment"]; result = {}
    if exp == "r0": return result
    for s, scene in enumerate(cfg["scenarios"]):
        methods = scene.get("methods", cfg.get("methods", [])) if exp in ("r2","r1_overlay") else [x["id"] for x in cfg["perturbations" if exp == "r1" else "comparisons"]]
        for method in methods:
            result[(scene.get("id", str(s)), method)] = int(scene.get("repetitions", cfg.get("repetitions", 5)))
    return result


def coverage(run):
    result = []; exp = run["config"]["experiment"]
    for (scene, method), count in planned(run).items():
        rows = [r for r in run["rows"] if r["scenario"] == scene and method_key(r, exp) == method]
        n_ok = sum(r["status"] == "ok" for r in rows)
        n_quality = sum(retained(r, "quality_no_warning") for r in rows)
        row = {"run_id": run["manifest"]["run_id"], "experiment": exp, "split": run["config"]["split"],
            "scenario": scene, "method": method, "planned": count, "recorded": len(rows), "not_recorded": count - len(rows),
            "completed": n_ok, "quality_accepted": n_quality, "completion_rate": n_ok / count, "quality_rate": n_quality / count,
            "status_counts": json.dumps(dict(Counter(r["status"] for r in rows)), sort_keys=True),
            "quality_counts": json.dumps(dict(Counter(str(r.get("quality_status", "not_recorded")) for r in rows)), sort_keys=True)}
        if exp == "r2":
            eligible = not method.startswith("PE00") and method != "PE10-D"
            row.update(kappa3_estimator=eligible, kappa3_eligible_planned=count if eligible else 0,
                kappa3_estimates_defined=sum(r["status"] == "ok" and metric_value(r, "estimated_kappa3") is not None for r in rows) if eligible else 0,
                rho_estimates_defined=sum(r["status"] == "ok" and metric_value(r, "estimated_kappa2") is not None for r in rows))
            for flag in ("boundary_zero", "boundary_upper", "moment_negative_raw", "moment_lower_clipped", "moment_upper_clipped"):
                defined = [r[flag] for r in rows if isinstance(r.get(flag), bool) and (eligible or flag.startswith("moment_"))]
                row[flag + "_defined"] = len(defined); row[flag + "_true"] = sum(defined)
                row[flag + "_rate_defined"] = sum(defined) / len(defined) if defined else None
        if exp=="r1_overlay":
            row.update(fit_status_counts=json.dumps(dict(Counter(str(r.get("fit_status")) for r in rows)),sort_keys=True),
                fit_quality_counts=json.dumps(dict(Counter(str(r.get("fit_quality_status")) for r in rows)),sort_keys=True),
                posterior_status_counts=json.dumps(dict(Counter(str(r.get("posterior_status")) for r in rows)),sort_keys=True),
                posterior_quality_counts=json.dumps(dict(Counter(str(r.get("posterior_quality_status")) for r in rows)),sort_keys=True),
                fit_stage_status_recorded=sum(r.get("fit_phase_status") is not None or r.get("fit_status") is not None for r in rows),
                posterior_stage_status_recorded=sum(r.get("posterior_status") is not None for r in rows),
                parameter_fits_attempted=sum(r.get("fit_attempted") is True for r in rows),
                matched_posteriors_attempted=sum(r.get("posterior_attempted") is True for r in rows))
        result.append(row)
    return result


def metric_summaries(run):
    exp = run["config"]["experiment"]
    if exp not in ("r1", "r2","r1_overlay"): return []
    results = []; metrics = METRICS_R2 if exp == "r2" else tuple(dict.fromkeys((*METRICS_R1,*METRICS_R2))) if exp=="r1_overlay" else METRICS_R1
    for scene, method in planned(run):
        group = [r for r in run["rows"] if r["scenario"] == scene and method_key(r, exp) == method]
        for scope in SCOPES:
            rows = [r for r in group if retained(r, scope)]
            for metric in (*metrics, "rmse_kappa2", "rmse_kappa3"):
                base = "kappa2_error" if metric == "rmse_kappa2" else "kappa3_error" if metric == "rmse_kappa3" else metric
                values = [metric_value(r, base) for r in rows]
                estimate = summarize(values, [r["instance_id"] for r in rows], [run["manifest"]["run_id"], scene, method, scope, metric], transform="rmse" if metric.startswith("rmse_") else "mean")
                if not group: continue
                results.append({"run_id": run["manifest"]["run_id"], "experiment": exp, "split": run["config"]["split"],
                    "scenario": scene, "method": method, "scope": scope, "metric": metric,
                    "planned_graphs": planned(run)[(scene, method)], "completed_graphs_in_scope": len(rows),
                    **{k: group[0].get(k) for k in ("n", "kappa2", "kappa3", "sigma_u", "information_regime", "perturbation_kind", "perturbation_value")}, **estimate})
    return results


def paired_differences(run):
    exp = run["config"]["experiment"]
    if exp not in ("r1", "r2","r1_overlay"): return []
    results = []; pairs = PAIRS_R2 if exp == "r2" else [("PE01-D","PE01-U")] if exp=="r1_overlay" else [(x["id"], "reference") for x in run["config"]["perturbations"] if x["id"] != "reference"]
    metrics = ("logmae_rho_candidate", "logmae_rho_all", "mse_rho_candidate", "kappa3_absolute_error", "kappa3_error", "runtime_seconds") if exp == "r2" else METRICS_R1
    for scene in sorted({r["scenario"] for r in run["rows"]}):
        subset = [r for r in run["rows"] if r["scenario"] == scene]
        for left, right in pairs:
            declared={method_key(r,exp) for r in subset}
            if left not in declared or right not in declared:continue
            for scope in SCOPES:
                l = {r["instance_id"]: r for r in subset if method_key(r, exp) == left and retained(r, scope)}
                r = {r["instance_id"]: r for r in subset if method_key(r, exp) == right and retained(r, scope)}
                common = sorted(l.keys() & r.keys())
                for identity in common:
                    if (l[identity]["graph_hash"], l[identity]["truth_hash"]) != (r[identity]["graph_hash"], r[identity]["truth_hash"]):
                        raise ValueError("Paired methods do not have identical G/H")
                for metric in metrics:
                    values = []; both_inf = 0
                    for identity in common:
                        a, b = metric_value(l[identity], metric), metric_value(r[identity], metric)
                        if a is None or b is None: values.append(None)
                        elif np.isinf(a) and a == b:
                            both_inf += 1; values.append(None)
                        else: values.append(a - b)
                    estimate = summarize(values, common, [run["manifest"]["run_id"], scene, left, right, scope, metric])
                    results.append({"run_id": run["manifest"]["run_id"], "experiment": exp, "split": run["config"]["split"],
                        "scenario": scene, "left": left, "right": right, "direction": "left_minus_right", "scope": scope,
                        "metric": metric, "n_common_graphs": len(common), "both_infinite_undefined_differences": both_inf,
                        "quality_selection_note": "pairwise no-warning intersection; conditional on retained graphs" if scope != "all_completed" else "warnings retained", **estimate})
    return results


def gate_b(summary):
    rows = []; frame = pd.DataFrame(summary)
    if frame.empty: return rows
    df = frame[(frame.experiment == "r2") & (frame.split == "development") & (frame.scope == "all_completed") & (frame.sigma_u == 0)]
    for (run_id, n, method), sub in df.groupby(["run_id", "n", "method"], sort=True):
        if n not in (300, 1000): continue
        positive = sub[sub.kappa3 > 0]; null = sub[sub.kappa3 == 0]
        def item(part, metric, field="value"):
            values = part[part.metric == metric]
            return values.iloc[0][field] if len(values) == 1 else None
        bias = item(positive, "kappa3_relative_error")
        rows.append({"run_id": run_id, "n": n, "method": method,
            "information_regime": positive.information_regime.iloc[0] if len(positive) else None,
            "graph_only_new_estimator": method in ("PE04", "PE05", "PE07-U", "PE08-U"),
            "positive_relative_bias": bias, "positive_kappa3_rmse": item(positive, "rmse_kappa3"),
            "positive_defined_graphs": item(positive, "kappa3_relative_error", "n_defined"),
            "absolute_mean_relative_bias_at_most_point2": abs(bias) <= .2 if bias is not None and np.isfinite(bias) else None,
            "null_mean_kappa3": item(null, "estimated_kappa3"), "null_kappa3_rmse": item(null, "rmse_kappa3"),
            "null_mean_false_expected_triples": item(null, "null_false_expected_triples"),
            "status": "development_descriptive_diagnostic_only", "gate_c_d_e_f": "not_evaluated"})
    return rows


def em_analysis(run, root):
    if run["config"]["experiment"] != "r0_em": return [], [], []
    fits, trajectories, comparisons = [], [], []
    for row in run["rows"]:
        path = root / row.get("artifact_path", "")
        if not path.is_file():
            # resource-skipped rows still have their comparison under the
            # declared instance directory even when no artifact_path is set.
            path = run["directory"] / "instances" / row["instance_id"] / row["comparison_id"] / "comparison.json"
        if not path.exists(): continue
        result = json.loads(path.read_text())
        if result.get("status") != "completed": continue
        context = {k: row.get(k) for k in ("run_id", "scenario", "instance_id", "graph_hash", "truth_hash", "n", "comparison_id", "quality_status")}
        case=run["directory"]/"instances"/row["instance_id"]
        oracle=json.loads((case/"oracle_parameters.json").read_text());graph=json.loads((case/"graph.json").read_text())
        pair_order=list(combinations(range(row["n"]),2));observed={tuple(a) for a in graph["edges"]}
        candidate_pairs={a for e in combinations(range(row["n"]),3) if all(a in observed for a in combinations(e,2)) for a in combinations(e,2)}
        real=np.repeat(oracle["rho"],len(pair_order)) if oracle["rho_kind"]=="uniform_scalar" else np.asarray(oracle["rho_values"])
        finals = {}
        for kind in ("exact", "mcem"):
            estimate = result[kind + "_estimate"]; d = estimate["diagnostics"]; trace = d.get("trace", [])
            final = d.get("objective_value"); finals[kind] = final
            fitted_map={tuple(v["pair"]):v["probability"] for v in estimate.get("rho",[])}
            parameter_error={}
            if set(fitted_map)==set(pair_order):
                fitted=np.array([fitted_map[a] for a in pair_order])
                for subset,mask in (("all",np.ones(len(pair_order),bool)),("candidate",np.array([a in candidate_pairs for a in pair_order]))):
                    rr,ff=real[mask],fitted[mask]
                    parameter_error["rho_mse_"+subset]=float(np.mean((rr-ff)**2)) if len(rr) else None
                    parameter_error["rho_logmae_"+subset]=None if not len(rr) or np.any(rr==0) else math.inf if np.any(ff==0) else float(np.mean(np.abs(np.log(ff/rr))))
            evidence_values=[v["observed_objective"] for v in trace];proxy_values=[v["best_state_joint_proxy"] for v in trace]
            best_evidence=int(np.argmax(evidence_values)) if trace else None;best_proxy=int(np.argmax(proxy_values)) if trace else None
            discordant=sum((evidence_values[i]-evidence_values[j])*(proxy_values[i]-proxy_values[j])<0 for i in range(len(trace)) for j in range(i))
            fits.append({**context, "fit_kind": kind, "status": d.get("status"), "converged": d.get("converged"),
                "convergence_reason": d.get("convergence_reason"), "final_pi": estimate.get("pi"),
                "final_kappa3": estimate.get("pi") * math.comb(row["n"] - 1, 2) if estimate.get("pi") is not None else None,
                "objective_value": final, "wall_seconds": d.get("wall_seconds"), "trace_points": len(trace),
                "mstep_failures": d.get("mstep_failures"), "sampling_warning_count": d.get("sampling_warning_count"),
                "initial_parameter_digest": d.get("initial_parameter_digest"), "objective_type": d.get("objective_type"),
                "kappa3_error":(estimate["pi"]-oracle["pi"])*math.comb(row["n"]-1,2) if estimate.get("pi") is not None else None,
                "best_observed_objective_iteration":best_evidence,"best_proxy_iteration":best_proxy,
                "proxy_observed_ranking_discordant_state_pairs":discordant,
                "observed_objective_decreases":int(np.sum(np.diff(evidence_values)<-1e-8)),**parameter_error})
            for entry in trace:
                trajectories.append({**context, "fit_kind": kind, **{k: v for k, v in entry.items() if scalar(v)},
                    "q_change_same_estep": (entry.get("preceding_mstep") or {}).get("q_change_same_estep")})
        profile = (result.get("uniform_profile") or {}).get("best_found") or {}
        comparisons.append({**context, "same_initialization": result.get("same_initialization"), "same_penalty": result.get("same_penalty"),
            "mcem_minus_exact_observed_objective": finals["mcem"] - finals["exact"] if finals.get("mcem") is not None and finals.get("exact") is not None else None,
            "profile_best_minus_exact": profile.get("objective_value") - finals["exact"] if profile.get("objective_value") is not None and finals.get("exact") is not None else None,
            "profile_status": (result.get("uniform_profile") or {}).get("status"), "global_optimum_certified": False,
            "saved_comparison_sha256": sha256_file(path)})
    return fits, trajectories, comparisons


def sensitivity_artifacts(run):
    if run["config"]["experiment"] != "r1": return [], [], []
    joints, conditionals, pairing = [], [], []
    groups = defaultdict(list)
    for row in run["rows"]: groups[row["instance_id"]].append(row)
    for identity, rows in sorted(groups.items()):
        case = run["directory"] / "instances" / identity
        path = case / "reference_joint_samples.json"
        if path.exists():
            data = json.loads(path.read_text()); diag = data.get("diagnostics", {})
            component_diag=[c.get("sampling_diagnostics",{}) for c in diag.get("components",[]) if c.get("kind")=="native_kernel_gibbs_endpoints"]
            warning_components=sum(bool(c.get("warnings")) or c.get("convergence_assessment")=="engineering_warning" for c in component_diag)
            ess=[c["ess"] for c in component_diag if c.get("ess") is not None]
            rhat=[c["rhat"] for c in component_diag if c.get("rhat") is not None]
            joints.append({"run_id": run["manifest"]["run_id"], "instance_id": identity, "scenario": rows[0]["scenario"],
                "graph_hash": rows[0]["graph_hash"], "inference_seed": data.get("inference_seed"),
                "retained_sparse_joint_states": len(data["joint_samples"]), "candidate_count": len(data["candidates"]),
                "status": diag.get("status"), "sampling_quality": diag.get("sampling_quality"), "file_sha256": sha256_file(path),
                "gibbs_components":len(component_diag),"warning_components":warning_components,
                "sparse_component_quality":"engineering_warning" if warning_components else "not_applicable_all_exact" if not component_diag else "diagnostics_defined_no_warning" if rhat and ess else "undefined_constant_or_missing",
                "minimum_defined_ess":min(ess) if ess else None,"maximum_defined_rhat":max(rhat) if rhat else None,
                "quality_note":"computed from sparse retained-state component diagnostics; complete is not mixing proof",
                "samples_content_hash": data.get("samples_content_hash"), "purpose": data.get("purpose")})
        pairing.append({"run_id": run["manifest"]["run_id"], "instance_id": identity, "scenario": rows[0]["scenario"],
            "perturbation_records": len(rows), "graph_hashes": len({r["graph_hash"] for r in rows}),
            "truth_hashes": len({r["truth_hash"] for r in rows}), "inference_seeds": len({r["inference_seed"] for r in rows}),
            "direction_hashes": len({r["error_direction_hash"] for r in rows}),
            "joint_reference_hashes": len({r["reference_joint_samples_hash"] for r in rows})})
        if any(pairing[-1][key] != 1 for key in ("graph_hashes", "truth_hashes", "inference_seeds", "direction_hashes", "joint_reference_hashes")):
            raise ValueError("R1 intervention pairing/stream invariance failed")
        truth = {tuple(e) for e in json.loads((case / "truth.json").read_text())["hyperedges"] if len(e) == 3}
        for row in rows:
            path = case / row["condition_id"] / "conditional_errors.json"
            if not path.exists(): continue
            values = json.loads(path.read_text()); grouped = defaultdict(list)
            for v in values:
                grouped[(v["conditioning"], "true" if tuple(v["edge"]) in truth else "false")].append(v)
            for (conditioning, stratum), items in grouped.items():
                record = {k: row.get(k) for k in ("run_id", "scenario", "instance_id", "condition_id", "perturbation_kind", "perturbation_value", "quality_status")}
                record.update(conditioning=conditioning, candidate_label=stratum, candidates=len(items), artifact_sha256=sha256_file(path))
                for metric in ("log_odds_change", "absolute_log_odds_bound", "probability_difference", "probability_difference_bound",
                               "mean_signed_background_log_error", "mean_absolute_log_odds_bound", "q05_absolute_log_odds_bound", "q95_absolute_log_odds_bound"):
                    a = [num(v.get(metric)) for v in items]; a = [v for v in a if v is not None]
                    record[metric] = float(np.mean(a)) if a else None
                conditionals.append(record)
    return joints, conditionals, pairing


def enrich_sensitivity(run):
    """Compare saved marginal estimates with the matching component bounds.

    Averaging bounds over components without candidate weights is not a bound
    on the candidate-average error.  Both definitions are retained explicitly.
    """
    if run["config"]["experiment"]!="r1":return []
    audit=[];references={}
    for row in run["rows"]:
        if row["status"]!="ok":continue
        case=run["directory"]/"instances"/row["instance_id"]
        if row["instance_id"] not in references:
            references[row["instance_id"]]={tuple(x["edge"]):x["probability"] for x in json.loads((case/"reference/higher_prob.json").read_text())}
        baseline=references[row["instance_id"]];output=case/row["condition_id"]
        current={tuple(x["edge"]):x["probability"] for x in json.loads((output/"higher_prob.json").read_text())}
        bound=json.loads((output/"sensitivity_bounds.json").read_text());total=0.;count=0
        for k,component in enumerate(bound["components"]):
            candidates=[tuple(e) for e in component["candidates"]];deltas=[abs(current[e]-baseline[e]) for e in candidates]
            total+=len(candidates)*component["tv_bound"];count+=len(candidates)
            audit.append({"run_id":row["run_id"],"scenario":row["scenario"],"instance_id":row["instance_id"],"condition_id":row["condition_id"],
                "component":k,"candidate_count":len(candidates),"component_tv_bound":component["tv_bound"],
                "bound_is_exact_oscillation":component["exact"],"empirical_marginal_mae":float(np.mean(deltas)),
                "empirical_maximum_marginal_change":max(deltas),"apparent_bound_excess":max(0.,max(deltas)-component["tv_bound"]),
                "interpretation":"estimated marginals include MC error; an apparent excess is not a mathematical counterexample"})
        if count!=len(current):raise ValueError("Component candidate partition does not cover saved marginals")
        row["candidate_weighted_component_bound"]=total/count if count else 0.
    return audit


def overlay_analysis(runs,root):
    references={(r["run_id"],r["instance_id"]):r for run in runs if run["config"]["experiment"]=="r1" for r in run["rows"] if r["condition_id"]=="reference"}
    rows=[];summaries=[];checks=[]
    for run in runs:
        if run["config"]["experiment"]!="r1_overlay":continue
        for row in run["rows"]:
            base=references.get((row.get("reference_run_id"),row["instance_id"]))
            if base is None:raise ValueError("Overlay reference run must be included in this analysis")
            folder=root/base["run_id"]/"instances"/base["instance_id"]/"reference"
            valid=(row["graph_hash"]==base["graph_hash"] and row["truth_hash"]==base["truth_hash"] and row["inference_seed"]==base["inference_seed"])
            for field,filename in (("reference_record_sha256","record.json"),("reference_higher_prob_sha256","higher_prob.json")):
                if field not in row:raise ValueError("Overlay is missing required immutable reference hashes")
                valid=valid and row[field]==sha256_file(folder/filename)
            if not valid:raise ValueError("Overlay reference hashes or matched inference seed differ")
            checks.append({"run_id":row["run_id"],"instance_id":row["instance_id"],"method":row["method_id"],"reference_run_id":base["run_id"],"matched_graph_truth_seed_hashes":valid})
            record={**{k:v for k,v in row.items() if scalar(v)},"reference_quality_status":base.get("quality_status"),
                "scope_note":"added after development diagnosis; same original R1 graphs, not independent confirmation"}
            for metric in ("ap_3","f1_3","recall_3","fp_3","brier_3_feasible","nll_3_feasible"):
                a,b=metric_value(row,metric),metric_value(base,metric)
                record["delta_"+metric]=None if a is None or b is None or (np.isinf(a) and a==b) else a-b
            rows.append(record)
        for scene,method in planned(run):
            group=[r for r in rows if r["run_id"]==run["manifest"]["run_id"] and r["scenario"]==scene and r["method_id"]==method]
            for scope in SCOPES:
                retained_rows=[r for r in group if retained(r,scope) and (scope=="all_completed" or r.get("reference_quality_status")=="no_warning")]
                for metric in ("logmae_rho_candidate","marginal_mae_from_reference","delta_ap_3","delta_f1_3","delta_recall_3","delta_fp_3","delta_brier_3_feasible","delta_nll_3_feasible"):
                    estimate=summarize([metric_value(r,metric) for r in retained_rows],[r["instance_id"] for r in retained_rows],[run["manifest"]["run_id"],scene,method,scope,metric])
                    summaries.append({"run_id":run["manifest"]["run_id"],"scenario":scene,"method":method,"scope":scope,"metric":metric,**estimate})
    return rows,summaries,checks


def plot_overlay(summary,paired,overlay,root,out,index,sources):
    import matplotlib.pyplot as plt
    frame=pd.DataFrame(summary);pdiff=pd.DataFrame(paired);extra=pd.DataFrame(overlay)
    if extra.empty:return
    for scene in sorted(extra.scenario.unique()):
        controls=frame[(frame.experiment=="r1")&(frame.scenario==scene)&(frame.scope=="all_completed")]
        if controls.empty:continue
        data=[]
        with _style():
            fig,axes=plt.subplots(1,3,figsize=(14,4.5),layout="constrained")
            for ax,metric in zip(axes,("marginal_mae_from_reference","delta_ap_3","delta_f1_3")):
                for condition in controls.method.unique():
                    xp=controls[(controls.method==condition)&(controls.metric=="logmae_rho_candidate")]
                    yp=controls[(controls.method==condition)&(controls.metric==metric)] if not metric.startswith("delta_") else pdiff[(pdiff.experiment=="r1")&(pdiff.scenario==scene)&(pdiff.scope=="all_completed")&(pdiff.left==condition)&(pdiff.metric==metric.removeprefix("delta_"))]
                    if len(xp)!=1 or len(yp)!=1:continue
                    x,y=num(xp.iloc[0].value),num(yp.iloc[0].value)
                    if x is None or y is None or not np.isfinite([x,y]).all():continue
                    ax.plot(x,y,"o",color="#777777",markersize=4)
                    data.append({"scenario":scene,"series":"controlled_"+condition,"metric":metric,"logmae_candidate":x,"value":y,
                        "n_graphs":min(int(xp.iloc[0].n_defined),int(yp.iloc[0].n_defined))})
                for i,(method,part) in enumerate(extra[(extra.scenario==scene)&(extra.scope=="all_completed")].groupby("method",sort=True)):
                    xp=part[part.metric=="logmae_rho_candidate"];yp=part[part.metric==metric]
                    if len(xp)!=1 or len(yp)!=1:continue
                    xx,yy=xp.iloc[0],yp.iloc[0];x,y=num(xx.value),num(yy.value)
                    if x is None or y is None or not np.isfinite([x,y]).all():continue
                    ax.plot(x,y,marker=("*","P")[i%2],color=COLORS[i],markersize=11,label="MCEM "+method,linestyle="none")
                    if all(np.isfinite(v) for v in (xx.ci95_low,xx.ci95_high,yy.ci95_low,yy.ci95_high)):
                        ax.errorbar(x,y,xerr=[[max(0,x-xx.ci95_low)],[max(0,xx.ci95_high-x)]],yerr=[[max(0,y-yy.ci95_low)],[max(0,yy.ci95_high-y)]],fmt="none",color=COLORS[i],capsize=2)
                    data.append({"scenario":scene,"series":"actual_MCEM_"+method,"metric":metric,"logmae_candidate":x,"value":y,"n_graphs":yy.n_defined})
                ax.set(xlabel="Actual candidate-pair LogMAE",ylabel=metric.replace("_"," "))
                if metric.startswith("delta_"):ax.axhline(0,color="#555555",linestyle=":")
            axes[0].legend(fontsize=8);fig.suptitle("R1 same-graph MCEM overlay: "+scene)
            export(fig,"r1_mcem_overlay_"+scene,pd.DataFrame(data),"Grey points summarize controlled interventions; marked MCEM points use actual fits on the identical R1 graphs and matched posterior candidate universe/budget/seed. Intervals are 95% graph-bootstrap intervals; every point gives its defined graph count in CSV. If a stage fails, different series may have different valid graph subsets; deltas themselves always use the same-graph reference. This mechanism diagnostic was added after examining development results, is not preregistered confirmation, and cannot allocate complete causal shares: scalar LogMAE does not specify the full spatial error pattern. Public kappa3=1 matches this synthetic batch's true intensity. Fit quality and posterior quality remain separate in coverage tables; all completed warnings are retained.",root,out,index,sources)


def conditional_aggregate(rows):
    groups=defaultdict(list);results=[]
    keys=("run_id","scenario","condition_id","conditioning","candidate_label")
    for row in rows:groups[tuple(row[k] for k in keys)].append(row)
    metrics=("log_odds_change","absolute_log_odds_bound","probability_difference","probability_difference_bound",
             "mean_signed_background_log_error","mean_absolute_log_odds_bound")
    for identity,values in sorted(groups.items()):
        for metric in metrics:
            result=summarize([num(v.get(metric)) for v in values],[v["instance_id"] for v in values],[identity,metric])
            results.append({**dict(zip(keys,identity)),"metric":metric,"candidate_rows_total":sum(v["candidates"] for v in values),
                            "aggregation_note":"equal graph weight after within-graph candidate average",**result})
    return results


def export(fig, stem, frame, caption, root, out, figure_index, sources):
    import matplotlib
    stem=stem.replace(".","p")
    paths = _export(fig, out / "figures" / stem, frame, caption,
        {"analysis_script_sha256": sha256_file(Path(__file__)), "base_seed": BASE_SEED, "bootstrap": RESAMPLES,
         "bootstrap_unit": "independent_graph_within_scenario", "source_runs": sources,
         "extended_real_policy": "infinite retained, undefined separate, finite-only companions labelled",
         "software_skill": "scientific-visualization 1.4; provisional general research figures"}, overwrite=True)
    manifest_path = Path(paths["manifest.json"]); manifest = json.loads(manifest_path.read_text())
    for data in manifest["files"].values(): data["path"] = str(Path(data["path"]).relative_to(root))
    write_json(manifest_path, manifest)
    figure_index.append({"stem": stem, "alt_text": caption, "files": {k: str(Path(v).relative_to(root)) for k, v in paths.items()},
                         "matplotlib": matplotlib.__version__})


def plot_series(summary, root, out, index, sources):
    import matplotlib.pyplot as plt
    df = pd.DataFrame(summary)
    if df.empty: return
    for run_id, run in df[df.experiment == "r2"].groupby("run_id", sort=True):
        all_rows = run[run.scope == "all_completed"]
        uniform = bool((all_rows.sigma_u == 0).all())
        metrics = ("estimated_kappa3", "rmse_kappa3") if uniform else ("logmae_rho_candidate", "kappa3_absolute_error")
        if uniform:
            with _style():
                fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
                for col, null in enumerate((False, True)):
                    part = all_rows[(all_rows.kappa3 == 0) if null else (all_rows.kappa3 > 0)]
                    for row, metric in enumerate(metrics):
                        ax = axes[row, col]
                        n_values = sorted(part.n.unique())
                        for i, (method, values) in enumerate(part[part.metric == metric].groupby("method", sort=True)):
                            values = values.set_index("n").reindex(n_values)
                            y = pd.to_numeric(values.value).to_numpy(float); finite = np.isfinite(y); y[~finite] = np.nan
                            low = pd.to_numeric(values.ci95_low).to_numpy(float); high = pd.to_numeric(values.ci95_high).to_numpy(float)
                            ax.plot(n_values, y, marker=MARKERS[i % 8], color=COLORS[i % 8], linestyle=["-", "--", ":"][i % 3], label=method)
                            ok = finite & np.isfinite(low) & np.isfinite(high)
                            ax.errorbar(np.asarray(n_values)[ok], y[ok], yerr=[np.maximum(0, y[ok]-low[ok]), np.maximum(0, high[ok]-y[ok])], fmt="none", color=COLORS[i % 8], capsize=2)
                        ax.set(xscale="log", xlabel="Nodes n (log scale)", ylabel=metric.replace("_", " "), title="Null (true kappa3=0)" if null else "Positive (true kappa3=1)", ylim=(0, None))
                        ax.set_xticks(n_values, [str(v) for v in n_values])
                        if metric == "estimated_kappa3": ax.axhline(0 if null else 1, color="#555555", linestyle=":", linewidth=1)
                axes[0, 1].legend(fontsize=8, ncol=2)
                fig.suptitle(f"R2 uniform parameter estimation: {run.split.iloc[0]} (warnings retained)")
                cap = "Graph means and RMSE with 95% graph bootstrap intervals (2000 seeded resamples); independent graph counts and all missing/undefined values are in the CSV. PE00 estimates no pi and has gaps, not zero kappa3. Oracle-pi and public-fixed-prior methods are separate information conditions, not graph-only unknown-pi competitors. Missing methods at large n stay gaps. Interior uniform PE05 and PE07-U are algebraically equivalent under inactive parameter bounds; their agreement is not independent validation (see uniform_mom_cl_equivalence.md). Boundary behavior can differ. Development results do not establish confirmation or Gate C/D/E/F."
                export(fig, "r2_uniform_" + run_id.split("/")[-2] + "_" + run_id.split("/")[-1][:8], all_rows, cap, root, out, index, sources)
        else:
            scenes = sorted(all_rows.scenario.unique())
            with _style():
                fig, axes = plt.subplots(len(scenes), 2, figsize=(12, max(4, len(scenes)*3.3)), squeeze=False, layout="constrained")
                for row, scene in enumerate(scenes):
                    for col, metric in enumerate(metrics):
                        ax=axes[row,col]; part=all_rows[(all_rows.scenario==scene)&(all_rows.metric==metric)].sort_values("method")
                        y=part.value.to_numpy(float); finite=np.isfinite(y)
                        ax.plot(np.flatnonzero(finite), y[finite], "o", color=COLORS[col])
                        low=part.ci95_low.to_numpy(float);high=part.ci95_high.to_numpy(float);valid=finite&np.isfinite(low)&np.isfinite(high)
                        ax.errorbar(np.flatnonzero(valid),y[valid],yerr=[np.maximum(0,y[valid]-low[valid]),np.maximum(0,high[valid]-y[valid])],fmt="none",color=COLORS[col],capsize=2)
                        for j, v in enumerate(y):
                            if np.isinf(v): ax.text(j, .95, "inf", transform=ax.get_xaxis_transform(), ha="center")
                        ax.set(xticks=np.arange(len(part)),xticklabels=part.method, ylabel=metric.replace("_"," "),title=scene,ylim=(0,None))
                        ax.tick_params(axis="x",labelrotation=35)
                fig.suptitle(f"R2 parameter cases: {run.split.iloc[0]} (warnings retained)")
                export(fig,"r2_degree_"+run_id.split("/")[-2]+"_"+run_id.split("/")[-1][:8],all_rows,"R2 parameter-estimation graph means and 95% graph-bootstrap intervals for the displayed uniform/heterogeneous scenarios; infinite LogMAE is marked inf rather than silently removed. PE00/PE10 do not estimate kappa3, so their missing points are not zeros. Oracle-D/known-pi and public-fixed-prior information conditions are retained separately in CSV. This is the declared smoke/development split, not independent confirmation. No structure reconstruction or Gate C claim is made.",root,out,index,sources)


def plot_sensitivity(summary, paired, root, out, index, sources):
    import matplotlib.pyplot as plt
    df=pd.DataFrame(summary); pairs=pd.DataFrame(paired)
    if df.empty or pairs.empty: return
    selected=df[(df.experiment=="r1")&(df.scope=="all_completed")]
    for (run_id,scene),values in selected.groupby(["run_id","scenario"],sort=True):
        methods=list(dict.fromkeys(values.method)); x=np.arange(len(methods)); data=[]
        with _style():
            fig,axes=plt.subplots(3,2,figsize=(13,11),layout="constrained")
            for ax,metric,is_delta in zip(axes.ravel(),("logmae_rho_candidate","marginal_mae_from_reference","tv_global_bound","candidate_weighted_component_bound","ap_3","f1_3"),(False,False,False,False,True,True)):
                if is_delta:
                    part=pairs[(pairs.run_id==run_id)&(pairs.scenario==scene)&(pairs.scope=="all_completed")&(pairs.metric==metric)].set_index("left").reindex(methods)
                else: part=values[values.metric==metric].set_index("method").reindex(methods)
                y=part.value.to_numpy(float); low=part.ci95_low.to_numpy(float); high=part.ci95_high.to_numpy(float); finite=np.isfinite(y)
                ax.plot(x[finite],y[finite],"o",color=COLORS[0]); valid=finite&np.isfinite(low)&np.isfinite(high)
                ax.errorbar(x[valid],y[valid],yerr=[np.maximum(0,y[valid]-low[valid]),np.maximum(0,high[valid]-y[valid])],fmt="none",capsize=2,color=COLORS[0])
                ax.set(xticks=x,xticklabels=methods,ylabel=("Change vs reference: " if is_delta else "")+metric.replace("_"," "));ax.tick_params(axis="x",labelrotation=65)
                if is_delta: ax.axhline(0,color="#555555",linestyle=":")
                for label,yy,ll,hh in zip(methods,y,low,high):data.append({"condition":label,"metric":metric,"delta_from_reference":is_delta,"value":yy,"ci95_low":ll,"ci95_high":hh})
            fig.suptitle("R1 single-factor development: "+scene)
            cap="Points and 95% paired-graph bootstrap intervals use the same H/G for all 13 interventions; labels distinguish systematic, independent, node-shared, prior and multiplicative changes. The reference posterior is a Monte Carlo estimate when a component is not exact, so observed posterior differences contain sampling error; apparent bound excess is not a mathematical counterexample. All warnings are retained. Conditional-odds bounds and full marginal changes are distinct quantities; three conditioning sources remain separate in conditional_error_summary.csv."
            export(fig,"r1_"+run_id.split("/")[-2]+"_"+run_id.split("/")[-1][:8]+"_"+scene,pd.DataFrame(data),cap,root,out,index,sources)


def plot_em(comparisons,root,out,index,sources,n_levels):
    import matplotlib.pyplot as plt
    if not comparisons:return
    df=pd.DataFrame(comparisons);table=[]
    for (run_id,kind,n),part in df.groupby(["run_id","comparison_id","n"],sort=True):
        for metric in ("mcem_minus_exact_observed_objective","profile_best_minus_exact"):
            estimate=summarize([num(v) for v in part[metric]],[v for v in part.instance_id],[run_id,kind,n,metric])
            table.append({"run_id":run_id,"comparison":kind,"n":n,"metric":metric,**estimate})
    frame=pd.DataFrame(table)
    with _style():
        fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout="constrained")
        for ax,metric in zip(axes,("mcem_minus_exact_observed_objective","profile_best_minus_exact")):
            for i,(kind,part) in enumerate(frame[frame.metric==metric].groupby("comparison",sort=True)):
                part=part.set_index("n").reindex(n_levels);y=part.value.to_numpy(float);valid=np.isfinite(y)
                ax.plot(n_levels,y,marker=MARKERS[i%8],color=COLORS[i%8],label=kind,linestyle=["-","--",":"][i%3])
                low=part.ci95_low.to_numpy(float);high=part.ci95_high.to_numpy(float);ok=valid&np.isfinite(low)&np.isfinite(high)
                ax.errorbar(np.asarray(n_levels)[ok],y[ok],yerr=[np.maximum(0,y[ok]-low[ok]),np.maximum(0,high[ok]-y[ok])],fmt="none",capsize=2,color=COLORS[i%8])
            ax.axhline(0,color="#555555",linestyle=":");ax.set(xlabel="Nodes n",ylabel="Observed objective difference",title=metric.replace("_"," "))
        axes[0].legend(fontsize=8);fig.suptitle("R0 EM computational smoke: matched initial parameters and penalties")
        export(fig,"r0_em_matched_objective",frame,"Each point averages paired exact/MCEM fits on the same graphs (five planned per n); two fits are not two independent networks. The profile is a budgeted best-found value, not a global optimum certificate. CSV intervals are exploratory graph-bootstrap intervals. Failed/skipped fits remain in coverage denominators. Saved comparisons do not contain final structural probabilities/AP/F1; no inference was launched to invent those metrics.",root,out,index,sources)


def write_csv(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows,columns=None if rows else ["no_rows_from_complete_runs"]).to_csv(path,index=False)


def fmt(value):
    value=num(value)
    return "NA" if value is None else ("∞" if value==math.inf else "−∞" if value==-math.inf else f"{value:.4g}")


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--output",type=Path,default=Path("reports/revision/analysis"));parser.add_argument("--source-sha")
    parser.add_argument("--split",action="append",choices=("smoke","development"))
    parser.add_argument("--experiment",action="append",choices=("r0","r0_em","r1","r2","r1_overlay"))
    parser.add_argument("--release-source-sha",help="Optional later compatibility-release source, kept separate from study inputs")
    args=parser.parse_args(argv)
    root=args.root.resolve();out=args.output if args.output.is_absolute() else root/args.output;out.mkdir(parents=True,exist_ok=True)
    source_bytes=Path(__file__).read_bytes();script_sha=hashlib.sha256(source_bytes).hexdigest()
    source_snapshot=out/"analysis_sources"/(script_sha+".py");source_snapshot.parent.mkdir(exist_ok=True);source_snapshot.write_bytes(source_bytes)
    gate_path=root/"reports/revision/r0_gate.json"
    selected_source=args.source_sha or (json.loads(gate_path.read_text()).get("source_sha256") if gate_path.exists() else None)
    runs,skipped,registry=read_sources(root,selected_source,args.split,args.experiment);all_rows=[r for run in runs for r in run["rows"]];plans=declared_plans(root,runs)
    stability=[row for run in runs for row in enrich_sensitivity(run)]
    counts=[r for run in runs for r in coverage(run)];summaries=[r for run in runs for r in metric_summaries(run)]
    paired=[r for run in runs for r in paired_differences(run)];b=gate_b(summaries)
    overlay_rows,overlay_summary,overlay_checks=overlay_analysis(runs,root)
    em_fits=[];em_traces=[];em_comparisons=[];joints=[];conditionals=[];pairing=[]
    for run in runs:
        a,c,d=em_analysis(run,root);em_fits+=a;em_traces+=c;em_comparisons+=d
        a,c,d=sensitivity_artifacts(run);joints+=a;conditionals+=c;pairing+=d
    sources=[r["source"] for r in runs];figure_index=[]
    tables={"declared_run_plan.csv":plans,"execution_coverage.csv":counts,"all_records.csv":[{k:v for k,v in r.items() if scalar(v)} for r in all_rows],
        "metric_summary.csv":summaries,"paired_differences.csv":paired,"gate_b_development_diagnostic.csv":b,
        "em_fit_summary.csv":em_fits,"em_trajectories.csv":em_traces,"em_paired_comparisons.csv":em_comparisons,
        "reference_joint_coverage.csv":joints,"conditional_error_summary.csv":conditionals,
        "conditional_error_aggregate.csv":conditional_aggregate(conditionals),"r1_pairing_audit.csv":pairing,
        "posterior_component_stability.csv":stability}
    tables.update({"r1_overlay_graph_metrics.csv":overlay_rows,"r1_overlay_summary.csv":overlay_summary,"r1_overlay_pairing_audit.csv":overlay_checks})
    for name,rows in tables.items():write_csv(out/name,rows)
    plot_series(summaries,root,out,figure_index,sources);plot_sensitivity(summaries,paired,root,out,figure_index,sources)
    plot_overlay(summaries,paired,overlay_summary,root,out,figure_index,sources)
    em_n=sorted({scene["n"] for run in runs if run["config"]["experiment"]=="r0_em" for scene in run["config"]["scenarios"]})
    plot_em(em_comparisons,root,out,figure_index,sources,em_n)
    write_json(out/"figure_index.json",figure_index)
    manifest={"created_at_utc":datetime.now(timezone.utc).isoformat(),"analysis_script_sha256":sha256_file(Path(__file__)),
        "analysis_version":"revision_phase_ab_analysis_v1", "python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,
        "selected_source_sha256":selected_source,
        "study_source_sha256":selected_source,"compatibility_release_source_sha256":args.release_source_sha,
        "study_commits":sorted({r["manifest"].get("code_commit","") for r in runs}),
        "selected_splits":args.split,
        "selected_experiments":args.experiment,"analysis_source_snapshot":str(source_snapshot.relative_to(root)),
        "sources":sources,"revision_registry_sha256":sha256_file(registry) if registry.exists() else None,"skipped_incomplete_runs":skipped,
        "bootstrap_resamples":RESAMPLES,"base_seed":BASE_SEED,"quantile_convention":"empirical_order_statistic_inverted_cdf_extended_real",
        "scope":"development/smoke; no independent confirmation, no automated Gate C/D/E/F", "actual_completed_runs":len(runs),
        "planned_executions_in_complete_runs":sum(x["planned"] for x in counts),"recorded_executions":len(all_rows),
        "auxiliary_reference_joint_calls":len(joints),"em_comparisons":len(em_comparisons),"em_fits_saved":len(em_fits),
        "overlay_graph_method_records":len(overlay_rows),
        "overlay_fit_stage_statuses_recorded":sum(x.get("fit_stage_status_recorded",0) for x in counts),
        "overlay_posterior_stage_statuses_recorded":sum(x.get("posterior_stage_status_recorded",0) for x in counts),
        "overlay_parameter_fits_attempted":sum(x.get("parameter_fits_attempted",0) for x in counts),
        "overlay_matched_posteriors_attempted":sum(x.get("matched_posteriors_attempted",0) for x in counts),
        "uniform_equivalence_audit_sha256":sha256_file(root/"reports/revision/uniform_mom_cl_equivalence.md") if (root/"reports/revision/uniform_mom_cl_equivalence.md").exists() else None,
        "graphs_are_not_summed_across_reused_interventions":True,
        "table_hashes":{k:sha256_file(out/k) for k in tables},"figure_count":len(figure_index)}
    write_json(out/"analysis.json",manifest)
    lines=["# Revision Phase A/B 实际结果分析","","本报告仅分析完整run；所有数值均来自保存记录，没有启动拟合或推断。development/smoke不是独立确认。原E系列gate保持原样。", "",
        f"研究数据source：`{selected_source}`。后续兼容性修复发布source另列为`{args.release_source_sha or '由独立发布审计记录'}`，不回写研究数据、不事后更换参数或重标状态。", "",
        f"纳入{len(runs)}个完整run，计划调用{manifest['planned_executions_in_complete_runs']}、记录{len(all_rows)}。R1另有{len(joints)}个稀疏joint参考诊断，非主后验调用；EM保存{len(em_comparisons)}组比较、{len(em_fits)}份fit，不能当作双倍独立网络。", "",
        "## 完成与质量分母","","|run|计划|记录|完成|质量接受|","|---|---:|---:|---:|---:|"]
    byrun=defaultdict(lambda:Counter())
    for row in counts:
        for key in ("planned","recorded","completed","quality_accepted"):byrun[row["run_id"]][key]+=row[key]
    for run,values in sorted(byrun.items()):lines.append("|"+run+"|"+"|".join(str(values[k]) for k in ("planned","recorded","completed","quality_accepted"))+"|")
    lines += ["", "PE00/PE10只估计背景；其无π字段不计κ₃成功。每指标分别报告defined/finite/∞/undefined数量，不能用返回状态替代指标适用性。完整输出与双方法均无警告的配对子集同时保留；子集是条件性分析。", "",
        "## Gate B 开发诊断","","这里只列n300/1000阳性平均相对偏差、RMSE与null估计。|平均relative bias|≤0.2是开发诊断建议，不是完整一致性、Gate C或结构恢复成功。known-pi和公共固定π的匹配值不构成未知强度估计证据。", "",
        "|n|方法|阳性relative bias|κ₃ RMSE|null mean κ₃|建议偏差条件|","|---:|---|---:|---:|---:|---|"]
    for row in b:lines.append(f"|{row['n']}|{row['method']}|{fmt(row['positive_relative_bias'])}|{fmt(row['positive_kappa3_rmse'])}|{fmt(row['null_mean_kappa3'])}|{row['absolute_mean_relative_bias_at_most_point2']}|")
    lines += ["", "均匀PE05与PE07-U在解位于物理/数值参数域内部、约束不活跃时具有同一最优解，其一致不能当作两种独立原则的实证验证；边界解可能不同。证明及适用边界见reports/revision/uniform_mom_cl_equivalence.md，文件SHA记录在analysis.json。", ""]
    if overlay_rows:
        lines += ["## R1 同图MCEM补充诊断", "",f"本次另有{len(overlay_rows)}条图×方法组合记录；拟合与matched后验是两个计算阶段，分别保留状态/质量/计时，不是两倍独立网络。该补充是在看到开发诊断后执行，属于探索性机制补充，不是预注册确认。原R1同图、真值hash、参考记录hash及inference seed均逐项核查。", "", "MCEM点与受控干预按实际candidate LogMAE坐标并列；标量误差不能描述完整空间误差模式，因此仍不能由这些点分配完整因果份额。公共高阶度1与本批生成强度匹配，属于条件限制。具体配对变化与CI见r1_overlay_summary.csv，分阶段状态见execution_coverage.csv。", ""]
    def sm(run_id,scene,method,metric,field="value"):
        values=[r for r in summaries if r["run_id"]==run_id and r["scenario"]==scene and r["method"]==method and r["metric"]==metric and r["scope"]=="all_completed"]
        return values[0].get(field) if len(values)==1 else None
    for run in runs:
        rid=run["manifest"]["run_id"];cfg=run["config"]
        if cfg["experiment"]=="r2" and cfg["split"]=="development" and any(s.get("sigma_u",0)>0 for s in cfg["scenarios"]):
            lines += ["## R2 度异质开发：完整结果", "", "下表保留全部完成输出；优化无警告不等于参数准确，零估计也必须对照阳性损失。LogMAE为真实定义，含∞。", "", "|场景|方法|candidate LogMAE|κ₃均值|κ₃ MAE|κ₃ defined|", "|---|---|---:|---:|---:|---:|"]
            for scene,method in planned(run):
                lines.append(f"|{scene}|{method}|{fmt(sm(rid,scene,method,'logmae_rho_candidate'))}|{fmt(sm(rid,scene,method,'estimated_kappa3'))}|{fmt(sm(rid,scene,method,'kappa3_absolute_error'))}|{sm(rid,scene,method,'estimated_kappa3','n_defined')}|")
        if cfg["experiment"]=="r1":
            lines += ["## R1 受控干预：排序、工作点与边际变化", "", "下表以每图为单位平均，警告保留；40个H的13个耦合干预不是520个独立H。乘数非法时NA。", "", "|场景|干预|AP₃|F1₃|FP₃|边际MAE|候选加权分量界|", "|---|---|---:|---:|---:|---:|---:|"]
            for scene,method in planned(run):
                values=[sm(rid,scene,method,key) for key in ("ap_3","f1_3","fp_3","marginal_mae_from_reference","candidate_weighted_component_bound")]
                lines.append("|"+scene+"|"+method+"|"+"|".join(fmt(v) for v in values)+"|")
    if em_fits:
        lines += ["## R0 EM smoke：相同初值与罚项", "", "60组比较复用15张图，每组2个fit；以下为计算诊断，不是新的独立确认样本。", "", "|fit类型|停止/质量状态计数|", "|---|---|"]
        for kind in ("exact","mcem"):
            lines.append(f"|{kind}|{dict(Counter(r['status'] for r in em_fits if r['fit_kind']==kind))}|")
        lines += ["", "|比较类型|MCEM−exact目标均值|最小|最大|", "|---|---:|---:|---:|"]
        for kind in sorted({r["comparison_id"] for r in em_comparisons}):
            values=[r["mcem_minus_exact_observed_objective"] for r in em_comparisons if r["comparison_id"]==kind and r["mcem_minus_exact_observed_objective"] is not None]
            lines.append(f"|{kind}|{fmt(float(np.mean(values)) if values else None)}|{fmt(min(values) if values else None)}|{fmt(max(values) if values else None)}|")
    lines += ["", "## 解释边界", "", "- LogMAE中真实ρ>0且估计ρ=0时为∞，已从对应flag还原，未作为缺失剔除；双方∞的配对差不定义。finite_subset_mean只作明确条件性补充。", "- R1每图13干预共享H/G、误差方向与参考joint样本。独立、节点共享、真其余状态及固定参考样本三类条件不能混同；真实状态只用于诊断。", "- R1完整边缘差含MC误差；超过数值界不能自动称为理论反例。分量/全局界接近1时应报告其空泛性。", "- runtime_seconds包含核心计算以及评价/输出；monitored RSS仅在拟合或主posterior计算范围内采样，包含既有进程驻留内存，不是严格全流程增量内存。", "- 观测evidence、复合似然与legacy proxy目标数值不可直接跨目标排名；EM只在相同实际初值和罚项内比较。profile是best-found。", "- 未运行R3确认和R4–R7性能研究，未给Gate C/D/E/F结论。未保存指标不补零，也不另跑推断填充。", "", "## 文件与版本", "", "metric_summary.csv含逐指标分母、散布和CI；paired_differences.csv为逐图配对差及派生bootstrap种子。execution_coverage.csv保留计划分母/状态/边界与原矩截断。所有图有PNG/PDF/源CSV/图注及SHA清单。analysis.json记录脚本SHA、软件版本、原始run与表hash；analysis_sources保存每次实际执行的脚本原字节。", "", "图形规范采用Scientific Visualization技能v1.4；均为通用研究图，未选择或核验期刊排版要求。软件参考：Kassis等，Scientific Agent Skills，2026，https://doi.org/10.48550/arXiv.2609.00065（来源为本地技能元数据，本次未重新联网核查出版版本）。", ""]
    (out/"REPORT.md").write_text("\n".join(lines));(out/"README.md").write_text("See REPORT.md and analysis.json. Raw run artifacts are immutable. This is development-only analysis.\n")
    print(json.dumps({k:manifest[k] for k in ("actual_completed_runs","planned_executions_in_complete_runs","recorded_executions","auxiliary_reference_joint_calls","em_comparisons","figure_count")},indent=2))


if __name__=="__main__":main()
