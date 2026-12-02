#!/usr/bin/env python3
"""Read-only analysis of closed, checksum-verified D0/D1 runs.

No estimator, generator, latent sampler or old analysis module is imported.
Independent networks are the only replication unit used by the bootstrap.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sys

import numpy as np
import pandas as pd


BOOTSTRAP_MASTER = 20261202031
BOOTSTRAP_NAMESPACE = 991
GROUP = ["run_id", "experiment", "generator", "scenario", "n", "tau", "b", "method_id"]
COLORS = ["#0072B2", "#D55E00", "#009E73", "#882255", "#222222", "#332288", "#AA4499", "#44AA99"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", ">"]
PLOT_METHODS = ["MOM-RE3", "MOM-RE4", "PE03-D", "PE05-CAP4", "PE07-D"]


def compact_scenario(value):
    match = re.search(r"tau([0-9.]+)-b([0-9.]+)", str(value))
    if match:
        return f"tau={match[1]}, b={match[2]}"
    match = re.search(r"sigma([0-9.]+)", str(value))
    if match:
        return f"tau={match[1]}, b={'0' if '-null-' in str(value) else '1'}"
    return str(value)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def content_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def safe(value):
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [safe(v) for v in value]
    if isinstance(value, np.generic):
        return safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return "NaN" if math.isnan(value) else "Infinity" if value > 0 else "-Infinity"
    if isinstance(value, Path):
        return str(value)
    return value


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(safe(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def table(path, rows):
    rows = list(rows)
    fields = sorted({k for row in rows for k in row})
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(safe(v), sort_keys=True) if isinstance(v, (dict, list, tuple)) else v
                             for k, v in row.items()})


def numeric(value):
    if value is None or isinstance(value, bool):
        return None
    if value in ("Infinity", "+Infinity", "inf"):
        return math.inf
    if value in ("-Infinity", "-inf"):
        return -math.inf
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def metric(values):
    values = [numeric(v) for v in values]
    defined = [v for v in values if v is not None]
    finite = [v for v in defined if math.isfinite(v)]
    with np.errstate(invalid="ignore", over="ignore"):
        mean = float(np.mean(defined)) if defined else None
        sd = float(np.std(defined, ddof=1)) if len(defined) > 1 else None
    return {"defined": len(defined), "finite": len(finite), "infinite": len(defined) - len(finite),
            "undefined": len(values) - len(defined), "mean": mean, "sd": sd,
            "min": min(defined) if defined else None, "max": max(defined) if defined else None}


def identity(row):
    return (str(row.get("scenario_id", row.get("scenario"))), str(row.get("replicate")), row.get("method_id"))


def confined(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Artifact path escapes run: {name}")
    return path


def load_run(root, manifest_path):
    directory = manifest_path.parent
    manifest = read(manifest_path)
    experiment = manifest["experiment"]
    valid = manifest.get("status") == "completed" or (experiment == "d0_validation" and manifest.get("status") == "passed")
    if not valid:
        return None
    index_path = directory / "artifact_index.json"
    if sha(index_path) != manifest["artifact_index_sha256"]:
        raise ValueError(f"Run index hash mismatch: {directory}")
    index = read(index_path)
    actual = {str(p.relative_to(directory)) for p in directory.rglob("*")
              if p.is_file() and p.name not in {"run_manifest.json", "artifact_index.json"}}
    if actual != set(index):
        raise ValueError(f"Artifact index is not closed: {directory}; missing={set(index)-actual}, unindexed={actual-set(index)}")
    for name, digest in index.items():
        if sha(confined(directory, name)) != digest:
            raise ValueError(f"Artifact checksum mismatch: {directory / name}")
    config, source = read(directory / "config.json"), read(directory / "source_version.json")
    if content_hash(config) != manifest["config_hash"]:
        raise ValueError("Run configuration content hash mismatch")
    if source["source_sha256"] != manifest["source_sha256"] or content_hash(source["source_files"]) != source["source_sha256"]:
        raise ValueError("Frozen source content hash mismatch")
    rows = read(directory / "records.json")
    if len(rows) != manifest["records"]:
        raise ValueError("Manifest record count mismatch")
    run_id = str(directory.relative_to(root))
    metadata = {}
    units = []
    profiles, oracles, estimates = {}, {}, {}
    for name in index:
        path = directory / name
        if path.name == "instance.json":
            meta = read(path)
            parent = path.parent
            for input_name, digest in meta["input_files_sha256"].items():
                if sha(parent / input_name) != digest:
                    raise ValueError("Instance input checksum mismatch")
            if content_hash(read(parent / "graph.json")) != meta["graph_hash"]:
                raise ValueError("Generated graph content hash mismatch")
            if content_hash(read(parent / "truth.json")) != meta["truth_hash"]:
                raise ValueError("Generated truth content hash mismatch")
            if meta.get("reference_graph_hash", meta["graph_hash"]) != meta["graph_hash"]:
                raise ValueError("Historical graph does not match its reference")
            meta = {**meta, "run_id": run_id, "experiment": experiment,
                    "instance_path": str(parent.relative_to(root))}
            statistics = parent / "statistics.json"
            if statistics.exists():
                meta.update(read(statistics))
            units.append(meta)
            metadata[(str(meta["scenario_id"]), str(meta["replicate"]))] = meta
        elif path.name == "record.json":
            record = read(path)
            if record["source_sha256"] != manifest["source_sha256"]:
                raise ValueError("Method record source differs from closed run")
            for artifact, digest in record.get("artifacts", {}).items():
                if sha(path.parent / artifact) != digest:
                    raise ValueError("Method artifact checksum mismatch")
            key = identity(record)
            if (path.parent / "estimate.json").exists():
                estimates[key] = read(path.parent / "estimate.json")
            if (path.parent / "profile.json").exists():
                profiles[key] = read(path.parent / "profile.json")
                oracles[key] = read(path.parent / "oracle_profile.json")
    if experiment in {"d1_smoke", "d1_core", "d1_odds"}:
        expected_graphs = len(config["scenarios"]) * int(config["repetitions"])
    elif experiment == "d0_historical":
        expected_graphs = 60
    else:
        expected_graphs = 0
    if len(units) != expected_graphs:
        raise ValueError(f"Closed run has {len(units)} graph inputs, expected {expected_graphs}")
    if experiment == "d1_smoke" and expected_graphs != 50:
        raise ValueError("The first smoke design must have exactly 50 graph inputs")
    validation_report = None
    if experiment == "d0_validation":
        validation_report = read(directory / "validation.json")
        expected = len(config.get("monte_carlo_scenarios", []))*int(config.get("monte_carlo_repetitions", 0))
        valid = sum(row.get("status") == "generated" for row in rows)
        if len(rows) != expected or validation_report["planned_independent_graphs"] != expected or validation_report["valid_independent_graphs"] != valid:
            raise ValueError("Saved validation Monte Carlo counts disagree with actual graph records")
        if len(validation_report["records"]) != len(rows):
            raise ValueError("Validation report and closed run record counts differ")
        record_index = read(directory / "mc_record_index.json")
        identities = set()
        for row in rows:
            if row["source_sha256"] != manifest["source_sha256"] or row["config_hash"] != manifest["config_hash"]:
                raise ValueError("Validation graph source/configuration differs from its run")
            key = (int(row["scenario_id"]), int(row["replicate"]))
            if key in identities: raise ValueError("Duplicate validation graph identity")
            identities.add(key)
            parent = directory / "mc_instances" / f"s{key[0]:03d}-{key[1]:04d}"
            relative = str((parent / "record.json").relative_to(directory))
            if sha(parent / "record.json") != record_index[relative] or row["record_sha256"] != record_index[relative]:
                raise ValueError("Validation graph record checksum disagrees with its index")
            if row["status"] == "generated":
                graph, truth = read(parent / "graph.json"), read(parent / "truth.json")
                if content_hash({"n": graph["n"], "edges": graph["edges"]}) != row["graph_hash"]:
                    raise ValueError("Validation graph content hash mismatch")
                if content_hash({"n": truth["n"], "hyperedges": truth["hyperedges"]}) != row["truth_hash"]:
                    raise ValueError("Validation truth content hash mismatch")
        if len(record_index) != len(rows): raise ValueError("Validation MC index has missing or surplus records")
    else:
        by_key = {}
        for row in rows:
            key = identity(row)
            if key in by_key:
                raise ValueError("Duplicate graph-method record")
            by_key[key] = row
            meta = metadata[(key[0], key[1])]
            if row["graph_hash"] != meta["graph_hash"] or row["truth_hash"] != meta["truth_hash"]:
                raise ValueError("Method and instance graph/truth hashes differ")
            if row["source_sha256"] != manifest["source_sha256"] or row["config_hash"] != manifest["config_hash"]:
                raise ValueError("Method version/configuration differs from its run")
        # Never silently drop an expected but absent method record.
        for unit in units:
            if experiment == "d0_historical":
                methods = [*config["methods"], "D0-PROFILE"]
            else:
                scenario = config["scenarios"][int(unit["scenario_id"])]
                methods = ["STATISTICS"] if experiment == "d1_odds" else scenario.get("methods", config["methods"])
            for method in methods:
                key = (str(unit["scenario_id"]), str(unit["replicate"]), method)
                if key not in by_key:
                    row = {**unit, "method_id": method, "status": "missing_planned_record",
                           "quality_status": "failed", "information_regime": "graph_only", "oracle_access": False}
                    rows.append(row)
                    by_key[key] = row
    enriched = []
    for row in rows:
        enriched.append({**row, "run_id": run_id, "experiment": experiment,
                         "near_zero_tolerance": config.get("near_zero_tolerance", 1e-5)})
    return {"manifest": manifest, "config": config, "directory": directory,
            "manifest_sha256": sha(manifest_path), "index": index,
            "records": enriched, "units": units, "profiles": profiles,
            "oracles": oracles, "estimates": estimates,
            "validation_report": validation_report,
            "verified_artifacts": len(index),
            "verified_bytes": sum((directory / name).stat().st_size for name in index)}


def summarize(rows):
    groups = {}
    for row in rows:
        if row.get("method_id") in {"D0-PROFILE", "STATISTICS"} or "b" not in row:
            continue
        key = tuple(row.get(k) for k in GROUP)
        groups.setdefault(key, []).append(row)
    result = []
    for key, values in groups.items():
        stats = {k: v for k, v in zip(GROUP, key)}
        stats.update(planned_records=len(values), returned=sum(r.get("status") == "returned" for r in values),
                     no_warning=sum(r.get("quality_status") == "no_warning" for r in values),
                     statuses=dict(Counter(r.get("status", "missing") for r in values)),
                     fit_statuses=dict(Counter(r.get("fit_status", "missing") for r in values)),
                     quality_statuses=dict(Counter(r.get("quality_status", "missing") for r in values)))
        hats = [numeric(r.get("estimated_b")) for r in values]
        errors = [None if x is None else x - float(r["b"]) for x, r in zip(hats, values)]
        fields = {"estimated_b": hats, "b_bias": errors,
                  "b_absolute_error": [None if x is None else abs(x) for x in errors],
                  "b_squared_error": [None if x is None else x*x for x in errors],
                  "estimated_a_n": [r.get("estimated_a_n") for r in values],
                  "estimated_tau": [r.get("estimated_tau") for r in values],
                  "a_n_absolute_error": [r.get("a_n_absolute_error") for r in values],
                  "tau_absolute_error": [r.get("tau_absolute_error") if r.get("a_n") != 0 else None for r in values],
                  "runtime_seconds": [r.get("runtime_seconds") for r in values]}
        if float(key[GROUP.index("b")]) == 0:
            fields["null_model_expected_triples"] = [None if x is None else float(r["n"])*x/3 for x, r in zip(hats, values)]
        for name, data in fields.items():
            stats.update({f"{name}_{field}": value for field, value in metric(data).items()})
        mse = stats["b_squared_error_mean"]
        stats["b_rmse"] = None if mse is None else math.sqrt(mse)
        defined = [x for x in hats if x is not None]
        stats["exact_zero_count"] = sum(x == 0 for x in defined)
        stats["near_zero_count"] = sum(x is not None and x < r["near_zero_tolerance"] for x, r in zip(hats, values))
        stats["near_zero_denominator"] = len(defined)
        stats["actual_structure_fp_evaluated"] = False
        result.append(stats)
    return result


def paired(rows, bootstrap):
    groups = {}
    for row in rows:
        if "b" not in row or row.get("information_regime") != "graph_only" or row.get("method_id") == "D0-PROFILE":
            continue
        key = (row["run_id"], row["experiment"], row.get("generator"), row.get("scenario"), row.get("n"), row.get("tau"), row.get("b"))
        groups.setdefault(key, {}).setdefault(row["method_id"], {})[str(row["replicate"])] = row
    output = []
    for key, methods in groups.items():
        for left in ("MOM-RE3", "MOM-RE3-PILOT"):
            if left not in methods:
                continue
            for right in sorted(set(methods) - {left}):
                if left.endswith("PILOT") and right != "MOM-RE4-PILOT":
                    continue
                if not left.endswith("PILOT") and right.endswith("PILOT"):
                    continue
                reps = sorted(set(methods[left]) | set(methods[right]))
                for population in ("all_returned", "joint_no_warning"):
                    differences, returned_pairs = [], 0
                    missing_metric = nonfinite = 0
                    for rep in reps:
                        first, second = methods[left].get(rep), methods[right].get(rep)
                        if first is None or second is None:
                            continue
                        if first["graph_hash"] != second["graph_hash"] or first["truth_hash"] != second["truth_hash"]:
                            raise ValueError("Paired comparison does not use identical H/G")
                        if first.get("status") != "returned" or second.get("status") != "returned":
                            continue
                        if population == "joint_no_warning" and not all(r.get("quality_status") == "no_warning" for r in (first, second)):
                            continue
                        returned_pairs += 1
                        a, b = numeric(first.get("estimated_b")), numeric(second.get("estimated_b"))
                        if a is None or b is None:
                            missing_metric += 1
                            continue
                        difference = abs(a - float(first["b"])) - abs(b - float(second["b"]))
                        if math.isnan(difference):
                            missing_metric += 1
                        else:
                            differences.append(difference)
                            nonfinite += not math.isfinite(difference)
                    seed_tag = hashlib.sha256(repr((key, left, right, population)).encode()).digest()
                    seed = int(np.random.SeedSequence([BOOTSTRAP_MASTER, BOOTSTRAP_NAMESPACE,
                        int.from_bytes(seed_tag[:4], "big")]).generate_state(1)[0])
                    mean = float(np.mean(differences)) if differences else None
                    interval = (None, None)
                    one_sided_upper = None
                    if len(differences) >= 2 and nonfinite == 0:
                        rng = np.random.default_rng(seed)
                        sample = np.asarray(differences)
                        boot = sample[rng.integers(0, len(sample), (bootstrap, len(sample)))].mean(axis=1)
                        interval = tuple(float(v) for v in np.quantile(boot, [.025, .975]))
                        one_sided_upper = float(np.quantile(boot, .95))
                    output.append({**dict(zip(GROUP[:-1], key)), "left_method": left, "right_method": right,
                        "population": population, "planned_graph_pairs": len(reps), "returned_pairs": returned_pairs,
                        "defined_pairs": len(differences), "finite_pairs": len(differences) - nonfinite,
                        "undefined_metric_pairs": missing_metric, "infinite_pairs": nonfinite,
                        "mean_mae_difference_left_minus_right": mean, "ci95_low": interval[0], "ci95_high": interval[1],
                        "bootstrap_repetitions": bootstrap, "bootstrap_seed": seed, "independent_unit": "H/G instance",
                        "one_sided_95_upper": one_sided_upper,
                        "suggested_noninferiority_margin": .05,
                        "development_upper95_below_margin": None if one_sided_upper is None else one_sided_upper < .05,
                        "null_requires_separate_harm_assessment": key[-1] == 0,
                        "interval_kind": "exploratory paired graph percentile bootstrap; no multiplicity claim",
                        "noninferiority_confirmed": False})
    return output


def diagnostics_tables(runs):
    fitted_profiles, zero_scores, initials, moment_profiles, numerical = [], [], [], [], []
    for run in runs:
        rows = {identity(row): row for row in run["records"]}
        for key, profile in run["profiles"].items():
            row = rows[key]
            common = {k: row.get(k) for k in ("run_id", "experiment", "scenario", "replicate", "graph_hash", "n", "tau", "b")}
            for point in profile["points"]:
                d = point.get("decomposition", {})
                fitted_profiles.append({**common, "origin": "fitted_graph_only", "fixed_b": point["kappa3"],
                    "status": point["status"], "converged": point.get("converged"),
                    **{k: d.get(k) for k in ("L_E", "L_dep_scaled", "regularization", "objective", "identity_absolute_error", "objective_identity_absolute_error")},
                    "gradient_norm": point.get("gradient_norm"), "projected_gradient_norm": point.get("projected_gradient_norm"),
                    "initialization_objective_spread": point.get("initialization_objective_spread")})
                for index, record in enumerate(point["initializations"]):
                    initials.append({**common, "fixed_b": point["kappa3"], "initialization": index,
                        **{k: record.get(k) for k in ("kind", "seed", "status", "converged", "objective_value", "gradient_norm", "projected_gradient_norm", "iterations", "wall_seconds")}})
                if point["kappa3"] == 0 and "zero_scores" in point:
                    score = point["zero_scores"]
                    zero_scores.append({**common, "origin": "fitted_graph_only", "status": score["status"],
                        **score.get("analytic", {}), "local_gamma_threshold": score.get("local_gamma_threshold"),
                        "max_analytic_absolute_error": max(score.get("analytic_absolute_errors", {}).values(), default=None),
                        "old_problem_gradient_absolute_error": score.get("old_problem_gradient_absolute_error"),
                        "finite_differences": score.get("finite_differences")})
            oracle = run["oracles"][key]
            for fixed_b, point in zip(profile["grid"], oracle["points"]):
                fitted_profiles.append({**common, "origin": "oracle_true_background_diagnostic", "fixed_b": fixed_b,
                    **{k: point.get(k) for k in ("L_E", "L_dep_scaled", "regularization", "objective", "identity_absolute_error")}})
            score = oracle["zero_scores"]
            zero_scores.append({**common, "origin": "oracle_true_background_diagnostic", "status": score["status"],
                **score.get("analytic", {}), "local_gamma_threshold": score.get("local_gamma_threshold"),
                "max_analytic_absolute_error": max(score.get("analytic_absolute_errors", {}).values(), default=None),
                "finite_differences": score.get("finite_differences")})
        for key, estimate in run["estimates"].items():
            row = rows[key]
            diag = estimate["diagnostics"]
            common = {k: row.get(k) for k in GROUP + ["replicate", "graph_hash", "quality_status", "status"]}
            singular = diag.get("scaled_jacobian_singular_values", [])
            errors = [numeric(x) for x in diag.get("quadrature_scaled_error", [])]
            errors = [x for x in errors if x is not None]
            escalation = diag.get("quadrature_escalation", diag.get("numerical_escalation", diag.get("quadrature_refit")))
            numerical.append({**common, "fit_status": diag.get("status"),
                "estimated_b": estimate.get("kappa3"), "objective": diag.get("objective", diag.get("objective_value")),
                "quadrature_order": diag.get("quadrature_order"), "quadrature_audit_order": diag.get("quadrature_audit_order"),
                "max_quadrature_scaled_error": max(errors, default=None), "quadrature_warning": diag.get("quadrature_warning"),
                "weak_identification": diag.get("weak_identification"), "near_optimal_b_spread": diag.get("near_optimal_b_spread"),
                "jacobian_min_scaled_singular_value": min(singular, default=None),
                "jacobian_scaled_condition_number": diag.get("scaled_jacobian_condition_number"),
                "jacobian_coordinates": diag.get("jacobian_coordinates"),
                "held_out_f3_residual": diag.get("held_out_f3_residual"), "residuals": diag.get("residuals"),
                "boundary": diag.get("boundary"), "quadrature_escalation": escalation,
                "initializations": len(diag.get("initializations", [])),
                "wall_budget_exhausted": diag.get("wall_budget_exhausted")})
            for point in diag.get("profile", []):
                moment_profiles.append({**common, "fixed_b": point["b"], "objective": point.get("objective"),
                    "profile_status": point["status"], "converged": point.get("converged")})
    return fitted_profiles, zero_scores, initials, moment_profiles, numerical


def plots(output, records, summary, differences, units, profiles, scores, moment_profiles, numerical, validation_summaries):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    manifests = []
    figure_dir = output / "figures"
    figure_dir.mkdir(exist_ok=True)
    def save(fig, stem, data, caption):
        stem = stem.replace("/", "_")
        csv_path = figure_dir / f"{stem}.csv"
        table(csv_path, data)
        caption_path = figure_dir / f"{stem}.caption.md"
        caption_path.write_text(caption + "\n\nGeneral research figure; no journal-specific acceptance claimed. "
            "Raw rows and missing values are available in the CSV. Numeric refits, methods and starts are not new networks.\n")
        paths = [csv_path, caption_path]
        for extension in ("png", "pdf"):
            path = figure_dir / f"{stem}.{extension}"
            fig.savefig(path, dpi=200, facecolor="white", transparent=False)
            paths.append(path)
        manifests.append({"figure": stem, "caption": caption,
            "files": {str(p.relative_to(output)): sha(p) for p in paths},
            "width_inches": fig.get_figwidth(), "height_inches": fig.get_figheight(),
            "png_dpi": 200, "publisher_requirements": "not specified"})
        plt.close(fig)
    style = {"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
             "axes.spines.right": False, "axes.grid": True, "grid.alpha": .18,
             "pdf.fonttype": 42, "figure.facecolor": "white", "axes.facecolor": "white"}
    frame = pd.DataFrame(records)
    with plt.rc_context(style):
        if len(frame) and "estimated_b" in frame:
            fitted = frame[frame.method_id.isin(PLOT_METHODS + ["MOM-RE3-PILOT", "MOM-RE4-PILOT"])].copy()
            for (experiment, generator, n), data in fitted.groupby(["experiment", "generator", "n"], dropna=False):
                scenarios = list(data.scenario.drop_duplicates())
                cols = min(3, len(scenarios)); rows = math.ceil(len(scenarios)/cols)
                fig, axes = plt.subplots(rows, cols, figsize=(4.5*cols, 3.5*rows), layout="constrained", squeeze=False)
                for ax, scenario in zip(axes.flat, scenarios):
                    group = data[data.scenario == scenario]
                    methods = [m for m in PLOT_METHODS + ["MOM-RE3-PILOT", "MOM-RE4-PILOT"] if m in set(group.method_id)]
                    labels = []
                    for i, method in enumerate(methods):
                        part = group[group.method_id == method].sort_values("replicate")
                        parsed = pd.to_numeric(part.estimated_b, errors="coerce")
                        finite = part[np.isfinite(parsed)]
                        jitter = np.linspace(-.16, .16, len(finite)) if len(finite) else []
                        for j, (_, row) in enumerate(finite.iterrows()):
                            style_id = (PLOT_METHODS + ["MOM-RE3-PILOT", "MOM-RE4-PILOT"]).index(method)
                            ax.scatter(i+jitter[j], row.estimated_b, color=COLORS[style_id % len(COLORS)],
                                marker=MARKERS[style_id % len(MARKERS)] if row.quality_status == "no_warning" else "x", s=23, alpha=.8)
                        labels.append(f"{method}\n{len(finite)}/{len(part)}")
                    ax.axhline(float(group.iloc[0].b), color="#222222", linestyle="--", linewidth=1)
                    ax.set(xticks=range(len(methods)), xticklabels=labels, ylabel="Estimated b",
                           title=f"tau={group.iloc[0].tau:g}, true b={group.iloc[0].b:g}")
                    ax.tick_params(axis="x", labelrotation=35)
                    ax.set_ylim(bottom=min(-.05, ax.get_ylim()[0]))
                for ax in list(axes.flat)[len(scenarios):]: ax.set_visible(False)
                fig.suptitle(f"{experiment} | {generator} | n={int(n)}")
                save(fig, f"estimated_b_{experiment}_{generator}_n{int(n)}", data.to_dict("records"),
                    "Each point is one graph-method estimate; horizontal dashed lines show true b. "
                    "Distinct method markers indicate no-warning estimates; x marks quality warnings. "
                    "Counts under each method are finite estimates/planned records. Undefined or infinite estimates have no finite-axis point and remain explicit in the numeric tables; none are set to zero.")
            null = fitted[pd.to_numeric(fitted.b, errors="coerce") == 0]
            for (experiment, generator, n), data in null.groupby(["experiment", "generator", "n"], dropna=False):
                taus = sorted(data.tau.unique())
                fig, axes = plt.subplots(1, len(taus), figsize=(5*len(taus), 3.7), layout="constrained", squeeze=False)
                for ax, tau in zip(axes.flat, taus):
                    for method in PLOT_METHODS:
                        sample = pd.to_numeric(data[(data.tau == tau) & (data.method_id == method)].estimated_b, errors="coerce")
                        values = np.sort(sample[np.isfinite(sample)].to_numpy())
                        if not len(values): continue
                        i = PLOT_METHODS.index(method)
                        ax.step(values, np.arange(1, len(values)+1)/len(values), where="post",
                                color=COLORS[i], marker=MARKERS[i], markersize=3, label=f"{method}, n={len(values)}/{len(sample)}")
                    ax.set(xlabel="Estimated b on true null", ylabel="Empirical cumulative fraction", title=f"tau={tau:g}", ylim=(0, 1.03))
                    ax.set_xlim(left=min(0, ax.get_xlim()[0]))
                    ax.legend(fontsize=7)
                save(fig, f"null_estimate_ecdf_{experiment}_{generator}_n{int(n)}", data.to_dict("records"),
                    "Empirical distributions of finite b estimates on true b=0 graphs; exact zero estimates are retained. Each graph contributes once per method. "
                    "Legend counts are finite/planned fits; undefined/infinite values and fit failures remain in the full tables. "
                    "The implied count n*b_hat/3 is not an observed structural false-positive count. All returned qualities are included.")
        if profiles:
            data = pd.DataFrame(profiles)
            scenarios = list(data.scenario.drop_duplicates())
            components = [("L_E", "Edge log likelihood"), ("L_dep_scaled", "Dependence /(n-2)"),
                          ("regularization", "Negative penalty"), ("objective", "Total objective")]
            fig, axes = plt.subplots(4, len(scenarios), figsize=(4.5*len(scenarios), 10), layout="constrained", squeeze=False)
            shifted = []
            for column, scenario in enumerate(scenarios):
                group = data[data.scenario == scenario]
                for ri, (field, label) in enumerate(components):
                    ax = axes[ri, column]
                    for origin, part in group.groupby("origin"):
                        centered = []
                        for (_, rep), sample in part.groupby(["run_id", "replicate"]):
                            sample = sample.sort_values("fixed_b")
                            zero = sample[sample.fixed_b == 0]
                            if zero.empty or pd.isna(zero.iloc[0][field]): continue
                            delta = pd.to_numeric(sample[field], errors="coerce") - float(zero.iloc[0][field])
                            if field == "regularization": delta = -delta
                            centered.extend(zip(sample.fixed_b, delta))
                            if origin == "fitted_graph_only":
                                ax.plot(sample.fixed_b, delta, color="#0072B2", alpha=.14, linewidth=.65)
                            for x, y in zip(sample.fixed_b, delta):
                                shifted.append({"scenario": scenario, "replicate": rep, "origin": origin,
                                                "component": field, "fixed_b": x, "change_from_b0": y})
                        if centered:
                            means = pd.DataFrame(centered, columns=["b", "delta"]).groupby("b").delta.mean()
                            ax.plot(means.index, means.values, color="#0072B2" if origin == "fitted_graph_only" else "#D55E00",
                                marker="o" if origin == "fitted_graph_only" else "s", linestyle="-" if origin == "fitted_graph_only" else "--",
                                label="refitted background" if origin == "fitted_graph_only" else "true background (Oracle)", linewidth=1.5)
                    ax.axhline(0, color="#555555", linewidth=.6)
                    ax.set(xlabel="Fixed b", ylabel=f"Change: {label}")
                    if ri == 0: ax.set_title(compact_scenario(scenario))
            axes[0, 0].legend(fontsize=7)
            save(fig, "historical_composite_profiles", shifted,
                "Historical 60 development networks, reused for mechanism diagnosis. Changes are relative to each graph's b=0 point. "
                "Blue thin lines show individual refitted-background profiles; thick lines show graph means. Orange dashed lines use true backgrounds as a separate Oracle diagnostic. "
                "The negative-penalty panel is sign-reversed so its change contributes directly to the objective. No profile is a sampling confidence interval.")
        if scores:
            data = pd.DataFrame(scores)
            scenarios = list(data.scenario.drop_duplicates())
            fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
            for ri, (origin, color, marker, label) in enumerate((
                ("fitted_graph_only", COLORS[0], "o", "Fitted zero-model background"),
                ("oracle_true_background_diagnostic", COLORS[1], "s", "True background (Oracle)"))):
                for ax, field in zip(axes[ri], ("S_E", "S_D", "total")):
                    for i, scenario in enumerate(scenarios):
                        values = pd.to_numeric(data[(data.scenario == scenario) & (data.origin == origin)][field], errors="coerce").dropna()
                        ax.scatter(np.full(len(values), i)+np.linspace(-.06,.06,len(values)), values,
                            color=color, marker=marker, s=18, alpha=.7)
                    ax.axhline(0, color="#555555", linestyle="--", linewidth=1)
                    ax.set(xticks=range(len(scenarios)), xticklabels=[compact_scenario(s) for s in scenarios],
                           ylabel="Fixed-background derivative at b=0", title=field)
                    ax.tick_params(axis="x", labelrotation=20)
                axes[ri, 0].set_ylabel(label + "\nDerivative at b=0")
            save(fig, "historical_zero_scores", scores,
                "Each point is one historical graph's fixed-background one-sided derivative at b=0. Top-row blue circles use the refitted zero model; bottom-row orange squares use true backgrounds. "
                "Rows and contributions have separate, explicitly labelled vertical scales so all extreme Oracle values remain visible without hiding fitted zero-model scores. "
                "S_E is the edge contribution, S_D the scaled dependence contribution, and total their sum at omega=1. A negative local score does not certify a global zero optimum.")
        if differences:
            data = pd.DataFrame(differences)
            selected = data[(data.population == "all_returned") & (data.left_method == "MOM-RE3") &
                            data.right_method.isin(["PE03-D", "PE05-CAP4", "PE07-D", "MOM-RE4"])]
            for (experiment, generator, n), group in selected.groupby(["experiment", "generator", "n"], dropna=False):
                group = group.sort_values(["scenario", "right_method"])
                fig, ax = plt.subplots(figsize=(9, max(3, .25*len(group)+1)), layout="constrained")
                for i, (_, row) in enumerate(group.iterrows()):
                    mean, low, high = map(numeric, (row.mean_mae_difference_left_minus_right, row.ci95_low, row.ci95_high))
                    if mean is None or not math.isfinite(mean): continue
                    color = COLORS[i % len(COLORS)]
                    if low is not None and high is not None:
                        ax.plot([low, high], [i, i], color=color, linewidth=1.3)
                    ax.scatter(mean, i, color=color, marker=MARKERS[i % len(MARKERS)], s=25)
                ax.axvline(0, color="#555555", linestyle="--", linewidth=1)
                labels = [f"tau={r.tau:g}, b={r.b:g} vs {r.right_method}; n={r.defined_pairs}/{r.planned_graph_pairs}" for _, r in group.iterrows()]
                ax.set(yticks=range(len(group)), yticklabels=labels,
                       xlabel="MAE difference: MOM-RE3 minus comparator (positive is worse)",
                       title=f"{experiment} | {generator} | n={int(n)}; exploratory paired 95% CI")
                save(fig, f"paired_mae_{experiment}_{generator}_n{int(n)}", group.to_dict("records"),
                    f"Points are graph-paired mean absolute-error differences and bars are 95% percentile intervals from {int(group.iloc[0].bootstrap_repetitions):,} graph bootstrap draws. "
                    "Only pairs with both estimates defined contribute; labels retain defined/planned graph counts. All returned qualities are included. "
                    "These are development comparisons, without multiplicity-adjusted confirmation or equivalence claims; a CI containing zero does not establish equivalence.")
        odds = [row for row in units if row.get("generator") == "GEN-ODDS"]
        if odds:
            data = pd.DataFrame(odds)
            fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
            for i, ((tau, b), group) in enumerate(data.groupby(["tau", "b"])):
                for ax, field in zip(axes, ("false_triangles", "false_triangles_per_true_triad")):
                    summary_data = group.groupby("n")[field].agg(["mean", "std", "count"])
                    available = np.isfinite(pd.to_numeric(summary_data["mean"], errors="coerce"))
                    if available.any():
                        ax.errorbar(summary_data.index[available], summary_data.loc[available, "mean"], yerr=summary_data.loc[available, "std"],
                            marker=MARKERS[i], color=COLORS[i], capsize=3, label=f"tau={tau:g}, b={b:g}")
                    ax.set_xscale("log")
                    ax.set(xticks=sorted(data.n.unique()), xticklabels=[str(x) for x in sorted(data.n.unique())], xlabel="n (log scale)",
                           ylabel="False triangles F" if field == "false_triangles" else "F / realized true triads")
            # Set the baseline only after all series have expanded the limits;
            # setting it inside the loop disables autoscaling for later data.
            for ax in axes:
                ax.set_ylim(bottom=min(0., ax.get_ylim()[0]))
            axes[0].legend()
            save(fig, "gen_odds_false_triangle_trends", odds,
                "GEN-ODDS graphs only; fixed odds intensity a_infty=5, separated from matched finite-a_n experiments. Points are graph means and error bars are between-graph SD. "
                "The F/|Z| ratio is undefined when the realized true-triad count is zero, including all true-null graphs; those ratios remain missing and are never set to zero. "
                "F counts triangles whose own true triad is absent, not an algorithm's predicted false positives.")
        if moment_profiles:
            data = pd.DataFrame(moment_profiles)
            data = data[data.method_id == "MOM-RE3"]
            for (experiment, generator, n), group in data.groupby(["experiment", "generator", "n"], dropna=False):
                scenarios = list(group.scenario.drop_duplicates())
                cols = min(3, len(scenarios)); rows = math.ceil(len(scenarios)/cols)
                fig, axes = plt.subplots(rows, cols, figsize=(4*cols, 3*rows), layout="constrained", squeeze=False)
                plotted = []
                for ax, scenario in zip(axes.flat, scenarios):
                    for (_, rep), part in group[group.scenario == scenario].groupby(["run_id", "replicate"]):
                        part = part.sort_values("fixed_b")
                        q = pd.to_numeric(part.objective, errors="coerce")
                        shifted = q - q.min()
                        ax.plot(part.fixed_b, shifted, color=COLORS[0], alpha=.4, marker=".", linewidth=.9)
                        plotted.extend({"scenario": scenario, "replicate": rep, "fixed_b": b, "Q_minus_grid_min": value}
                                       for b, value in zip(part.fixed_b, shifted))
                    ax.set(xlabel="Fixed b", ylabel="Q(b) minus graph grid minimum", title=compact_scenario(scenario))
                for ax in list(axes.flat)[len(scenarios):]: ax.set_visible(False)
                save(fig, f"moment_profiles_{experiment}_{generator}_n{int(n)}", plotted,
                    "Every line is one graph's best-found MOM-RE3 fixed-b minimum-distance profile, relative to its own minimum over this grid. "
                    "Missing/nonreturned profile points remain gaps. Flat profiles indicate numerical/statistical ambiguity; the curves are not confidence intervals.")
        if numerical:
            data = pd.DataFrame(numerical)
            data = data[data.method_id.isin(["MOM-RE3", "MOM-RE4"])]
            for (experiment, generator, n), group in data.groupby(["experiment", "generator", "n"], dropna=False):
                scenarios = list(group.scenario.drop_duplicates())
                fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
                transformed = []
                for ax, field, label in zip(axes, ("jacobian_scaled_condition_number", "max_quadrature_scaled_error"),
                    ("log10(scaled Jacobian condition number)", "log10(max normalized quadrature difference)")):
                    for i, scenario in enumerate(scenarios):
                        for method, offset, marker, color in (("MOM-RE3", -.12, "o", COLORS[0]), ("MOM-RE4", .12, "s", COLORS[1])):
                            sample = group[(group.scenario == scenario) & (group.method_id == method)]
                            numbers = pd.to_numeric(sample[field], errors="coerce")
                            positive = numbers[np.isfinite(numbers) & (numbers > 0)]
                            values = np.log10(positive.to_numpy())
                            ax.scatter(np.full(len(values), i+offset)+np.linspace(-.05,.05,len(values)), values,
                                       marker=marker, color=color, s=18, alpha=.75, label=method if i == 0 else None)
                            transformed.append({"scenario": scenario, "method_id": method, "metric": field,
                                "planned": len(sample), "positive_finite": len(positive), "exact_zero": int((numbers == 0).sum()),
                                "undefined_or_infinite": int((~np.isfinite(numbers)).sum()), "log10_values": values.tolist()})
                    ax.set(xticks=range(len(scenarios)), xticklabels=[compact_scenario(s) for s in scenarios], ylabel=label)
                    ax.tick_params(axis="x", labelrotation=25)
                axes[0].legend(fontsize=8)
                save(fig, f"numerical_condition_{experiment}_{generator}_n{int(n)}", transformed,
                    "Per-graph MOM-RE3/RE4 scaled-Jacobian condition numbers and normalized numerical quadrature differences, shown on explicit base-10 logarithms. "
                    "Only positive finite values have log-axis points; exact zeros, undefined and infinite counts are explicitly listed in the CSV and retained in numerical_quality.csv. "
                    "Different quadrature attempts remain one graph-method record; these are numerical diagnostics, not sampling uncertainty.")
        if validation_summaries:
            data = pd.DataFrame(validation_summaries)
            fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
            for ax, moment in zip(axes.flat, ("mu", "f2", "t_star", "f3")):
                group = data[data.moment == moment]
                for i, (_, row) in enumerate(group.iterrows()):
                    ax.plot([i, i], [row.ci_lower, row.ci_upper], color=COLORS[0], linewidth=1.5)
                    ax.scatter(i-.05, row.empirical_mean, marker="o", color=COLORS[0], s=24,
                               label="MC graph mean + interval" if i == 0 else None)
                    ax.scatter(i+.05, row.population_value, marker="x", color=COLORS[1], s=35,
                               label="analytic population moment" if i == 0 else None)
                ax.set(xticks=range(len(group)), xticklabels=[compact_scenario(s) for s in group.scenario], ylabel=moment, title=moment)
                ax.tick_params(axis="x", labelrotation=20)
            axes[0, 0].legend(fontsize=8)
            save(fig, "validation_monte_carlo_population_moments", validation_summaries,
                "Separate formula validation: empirical moment means from independently generated GEN-IID graphs compared with analytic population moments. "
                "Intervals are the saved Bonferroni-adjusted Student-t intervals with nominal 99% family target over 20 moment checks; finite-sample simultaneous coverage is not guaranteed. "
                "These 1,000 low-cost validation graphs do not enter estimator-performance or development-sample denominators. No parameters are fitted.")
    return manifests


def run_analysis(root, *, bootstrap=2000, source_hash=None, run_ids=None):
    root = Path(root).resolve()
    manifests = sorted((root / "stage3_runs").glob("**/run_manifest.json"))
    runs = []
    ignored = []
    for manifest in manifests:
        meta = read(manifest)
        run_id = str(manifest.parent.relative_to(root))
        if source_hash and meta.get("source_sha256") != source_hash: continue
        if run_ids and run_id not in run_ids: continue
        if meta.get("status") not in {"completed", "passed"}:
            ignored.append({"run_id": run_id, "status": meta.get("status")}); continue
        result = load_run(root, manifest)
        if result is not None: runs.append(result)
    if not runs:
        raise ValueError("No closed completed D0/D1 runs are available; no analysis was written")
    sources = {run["manifest"]["source_sha256"] for run in runs}
    if len(sources) != 1:
        raise ValueError("Completed runs contain multiple research source freezes; select exactly one with --source-hash to avoid counting repeated seeds as new graphs")
    script = Path(__file__).resolve()
    script_hash = sha(script)
    analysis_key = content_hash({"script_sha256": script_hash, "bootstrap": bootstrap,
        "runs": [r["manifest_sha256"] for r in runs]})[:16]
    output = root / "reports/stage3/analysis" / analysis_key
    output.mkdir(parents=True, exist_ok=True)
    snapshot = root / "reports/stage3/analysis_sources" / f"{script_hash}.py"
    snapshot.parent.mkdir(exist_ok=True)
    if snapshot.exists() and sha(snapshot) != script_hash: raise ValueError("Archived analysis source changed")
    if not snapshot.exists(): shutil.copyfile(script, snapshot)
    records = [row for run in runs for row in run["records"]]
    units = [row for run in runs for row in run["units"]]
    summaries = summarize(records)
    comparisons = paired(records, bootstrap)
    profile_rows, zero_rows, initial_rows, moment_profile_rows, numerical_rows = diagnostics_tables(runs)
    validation_summaries = [{**row, "run_id": run["manifest"]["run_id"]}
        for run in runs if run["validation_report"] is not None
        for row in run["validation_report"].get("monte_carlo_summaries", [])]
    quality_summaries = summarize([row for row in records if row.get("quality_status") == "no_warning"])
    files = {"all_records.csv": records, "data_units.csv": units,
             "parameter_summary.csv": summaries, "quality_subset_parameter_summary.csv": quality_summaries,
             "paired_b_mae_differences.csv": comparisons, "historical_profiles.csv": profile_rows,
             "historical_zero_scores.csv": zero_rows, "historical_profile_initializations.csv": initial_rows,
             "moment_profiles.csv": moment_profile_rows, "numerical_quality.csv": numerical_rows}
    files["validation_records.csv"] = [row for row in records if row["experiment"] == "d0_validation"]
    files["validation_statistics_summary.csv"] = validation_summaries
    quality_groups = {}
    for row in records:
        key = tuple(row.get(name) for name in GROUP)
        quality_groups.setdefault(key, []).append(row)
    quality_counts = []
    for key, values in quality_groups.items():
        statuses = Counter(row.get("quality_status", "not_applicable") for row in values)
        final_sampling = Counter(row.get("final_sampling_quality") for row in values
                                 if row.get("final_sampling_quality") is not None)
        assessed = sum(final_sampling.values())
        warnings = final_sampling.get("engineering_warning", 0) + final_sampling.get("warning", 0)
        quality_counts.append({**dict(zip(GROUP, key)), "planned_records": len(values),
            "returned_records": sum(row.get("status") == "returned" for row in values),
            "quality_status_counts": dict(statuses), "fit_status_counts": dict(Counter(row.get("fit_status") for row in values)),
            "final_sampling_assessed_calls": assessed, "final_sampling_quality_counts": dict(final_sampling),
            "final_sampling_warning_calls": warnings,
            "final_sampling_warning_fraction_of_assessed_calls": warnings / assessed if assessed else None,
            "warnings_are_not_new_independent_networks": True})
    files["method_quality_counts.csv"] = quality_counts
    math_rows = []
    math_counts = []
    for run in runs:
        validation = run["validation_report"]
        if validation is None: continue
        for section in ("exact_identities", "numerical_identities", "old_objective_identities"):
            payload = validation[section]
            checks = payload.get("checks", [])
            math_counts.append({"run_id": run["manifest"]["run_id"], "section": section,
                "status": payload["status"], "checks": len(checks),
                "passed": sum(bool(row.get("passed")) for row in checks),
                "failed": sum(not row.get("passed", False) for row in checks)})
            for index, check in enumerate(checks):
                math_rows.append({"run_id": run["manifest"]["run_id"], "section": section, "check_index": index,
                    **{name: check.get(name) for name in ("case", "check", "n", "alpha", "tau", "b", "pi", "graph_code", "omega",
                        "quadrature_order", "moment_max_absolute_error", "absolute_error", "passed", "best_fd_scaled_errors")}})
    files["mathematical_check_counts.csv"] = math_counts
    files["mathematical_checks.csv"] = math_rows
    odds_summaries = []
    odds_groups = {}
    for row in units:
        if row.get("generator") == "GEN-ODDS":
            key = tuple(row.get(k) for k in ("run_id", "generator", "n", "tau", "b", "a_infty"))
            odds_groups.setdefault(key, []).append(row)
    for key, values in odds_groups.items():
        summary = dict(zip(("run_id", "generator", "n", "tau", "b", "a_infty"), key))
        summary["independent_graphs"] = len(values)
        for name in ("false_triangles", "generated_triads", "T", "false_triangles_per_true_triad"):
            summary.update({f"{name}_{field}": value for field, value in metric([r.get(name) for r in values]).items()})
        odds_summaries.append(summary)
    files["gen_odds_statistics_summary.csv"] = odds_summaries
    zero_summary = []
    for origin in sorted({row["origin"] for row in zero_rows}):
        for scenario in sorted({row["scenario"] for row in zero_rows}):
            values = [row for row in zero_rows if row["origin"] == origin and row["scenario"] == scenario]
            item = {"origin": origin, "scenario": scenario, "graphs": len(values)}
            for name in ("S_E", "S_D", "total", "local_gamma_threshold", "max_analytic_absolute_error", "old_problem_gradient_absolute_error"):
                item.update({f"{name}_{field}": value for field, value in metric([r.get(name) for r in values]).items()})
            item["negative_total_score_count"] = sum(numeric(row.get("total")) is not None and numeric(row.get("total")) < 0 for row in values)
            zero_summary.append(item)
    files["historical_zero_score_summary.csv"] = zero_summary
    # The protocol's published pilot numbers are rounded historical references,
    # not fitting targets or formal acceptance tolerances.
    pilot_reference = {
        (.5, 1., "MOM-RE3-PILOT"): (.899351, .340187, .291967, 5.144884, .464580, 0),
        (1.5, 1., "MOM-RE3-PILOT"): (1.019509, .503074, .403365, 5.088356, 1.392275, 2),
        (1.5, 0., "MOM-RE3-PILOT"): (.152033, .189249, .152033, 4.717862, 1.376549, 10),
        (.5, 1., "MOM-RE4-PILOT"): (.920402, .340485, .284878, 5.110870, .458698, 0),
        (1.5, 1., "MOM-RE4-PILOT"): (1.515561, .977470, .983221, 4.277492, 1.735923, 3),
        (1.5, 0., "MOM-RE4-PILOT"): (.678528, .675354, .678528, 3.900669, 1.609707, 7),
    }
    pilot_rows = []
    for row in summaries:
        reference = pilot_reference.get((row["tau"], row["b"], row["method_id"]))
        if row["experiment"] != "d0_historical" or reference is None: continue
        entry = {k: row[k] for k in GROUP}
        for key, expected in zip(("estimated_b_mean", "estimated_b_sd", "b_absolute_error_mean", "estimated_a_n_mean", "estimated_tau_mean", "near_zero_count"), reference):
            actual = row.get(key)
            entry[f"{key}_actual"] = actual
            entry[f"{key}_protocol_rounded"] = expected
            entry[f"{key}_difference"] = None if actual is None else actual - expected
        entry["planned_graphs"] = row["planned_records"]
        entry["reference_is_an_acceptance_target"] = False
        pilot_rows.append(entry)
    files["historical_pilot_reproduction.csv"] = pilot_rows
    for name, rows in files.items(): table(output / name, rows)
    write(output / "all_records.json", records)
    write(output / "validation_records.json", [row for run in runs if run["manifest"]["experiment"] == "d0_validation" for row in run["records"]])
    counts = []
    for run in runs:
        manifest, config = run["manifest"], run["config"]
        counts.append({"run_id": manifest["run_id"], "experiment": manifest["experiment"],
            "source_sha256": manifest["source_sha256"], "config_hash": manifest["config_hash"],
            "closed_manifest_records": manifest["records"], "analysis_planned_records": len(run["records"]),
            "independent_graph_inputs": len(run["units"]),
            "historical_reused_graphs": len(run["units"]) if manifest["experiment"] == "d0_historical" else 0,
            "new_development_graphs": len(run["units"]) if manifest["experiment"] in {"d1_smoke", "d1_core", "d1_odds"} else 0,
            "validation_monte_carlo_graphs_planned": len(config.get("monte_carlo_scenarios", [])) * config.get("monte_carlo_repetitions", 0),
            "validation_monte_carlo_graphs": sum(row.get("status") == "generated" for row in run["records"]) if manifest["experiment"] == "d0_validation" else 0,
            "validation_monte_carlo_failures": sum(row.get("status") == "generation_failed" for row in run["records"]) if manifest["experiment"] == "d0_validation" else 0,
            "record_status_counts": dict(Counter(r.get("status", "missing") for r in run["records"])),
            "quality_counts": dict(Counter(r.get("quality_status", "not_applicable") for r in run["records"])),
            "verified_artifacts": run["verified_artifacts"], "verified_bytes": run["verified_bytes"]})
    table(output / "run_counts.csv", counts)
    figure_manifests = plots(output, records, summaries, comparisons, units, profile_rows, zero_rows, moment_profile_rows, numerical_rows, validation_summaries)
    write(output / "figure_manifest.json", figure_manifests)
    total_new = sum(c["new_development_graphs"] for c in counts)
    total_history = sum(c["historical_reused_graphs"] for c in counts)
    total_mc = sum(c["validation_monte_carlo_graphs"] for c in counts)
    report = ["# Stage 3 D0/D1 analysis", "", "This report contains development and mathematical diagnostics only. D2 confirmation, D3 structural performance and large D4/D5 studies have not been run by this analysis.", "",
        f"Verified {len(runs)} closed runs, {sum(c['verified_artifacts'] for c in counts):,} raw artifacts and {sum(c['verified_bytes'] for c in counts):,} bytes before analysis.",
        f"Independent input accounting: {total_history} historical reused graphs; {total_new} new smoke/core/ODDS graphs; {total_mc} separate formula-validation Monte Carlo graphs. Method records, optimizer starts, quadrature refits and bootstrap draws are not additional networks.", "",
        "Deterministic mathematical checks: " + "; ".join(f"{row['section']} {row['passed']}/{row['checks']} passed" for row in math_counts) + ". Detailed case counts are in mathematical_checks.csv and the original hashed validation.json.", "",
        "Expected complete bounded design: historical 60 reused; smoke 50 new; core 260 fitted-network inputs plus ODDS 180 statistics-only inputs; validation 1,000 low-cost formula-check graphs. Only completed runs listed in run_counts.csv contribute here; incomplete or absent later phases are not inferred complete.", "",
        "`parameter_summary.csv` reports all planned method rows in each completed run, status/quality denominators and defined/finite/infinite/undefined metric counts. Nonreturned and inapplicable estimates are not replaced by zero. `quality_subset_parameter_summary.csv` is conditional sensitivity analysis and does not replace the full report.", "",
        f"`paired_b_mae_differences.csv` uses identical run/scenario/replicate/H/G pairs, with positive differences meaning MOM-RE3 is worse. All-returned and joint-no-warning subsets are separate. The {bootstrap:,}-draw percentile bootstrap resamples whole graphs with fixed recorded seeds. These exploratory intervals do not establish equivalence or multiplicity-adjusted confirmation.", "",
        "The saved one-sided 95% bootstrap upper bound is compared with the protocol's suggested absolute .05 margin as a development screen. `noninferiority_confirmed` remains false because D2 confirmation has not occurred; null harm is assessed separately and cannot be offset by positive-condition benefits. An empty joint-no-warning subset has undefined differences and intervals.", "",
        "The null quantity n*b_hat/3 is the model-implied expected triad count, never an observed structural false-positive count. No structural predictions, AP, F1 or actual high-order FP were evaluated here. GEN-IID, historical/new GEN-CAL and GEN-ODDS are kept separate. CAL's fixed conditional mean-degree target is not exactly the IID population target.", "",
        "Profiles are numerical best-found objective curves, not confidence intervals. Exact b=0 and tau=0 comparisons, weak-identification flags and quadrature warnings remain visible. RE3-LEGACYDOMAIN is a supplemental comparison with the historical positive probability floor; it is not pooled into the main MOM-RE3 results. A numerical Q64/128-to-Q128/256 escalation remains the same graph/method fit.", "",
        f"Analysis script SHA256: `{script_hash}`. Exact archived source: `{snapshot.relative_to(root)}`. Input run manifests and every exported artifact are recorded in analysis_audit.json.", "",
        "Figures use explicit raw data, scoped Matplotlib styles and redundant markers; PNG/PDF/CSV/caption hashes are in figure_manifest.json. Publication-specific requirements are unspecified. Visual inspection remains a separate review step.", "",
        "Visualization workflow acknowledgement: scientific-visualization skill, Scientific Agent Skills by K-Dense; Kassis et al. (2026), arXiv:2609.00065, https://doi.org/10.48550/arXiv.2609.00065. Bibliographic metadata is reused from the project acknowledgement, not newly independently verified.", ""]
    (output / "REPORT.md").write_text("\n".join(report))
    outputs = {str(p.relative_to(output)): sha(p) for p in sorted(output.rglob("*"))
               if p.is_file() and p.name != "analysis_audit.json"}
    audit = {"status": "completed", "analysis_key": analysis_key, "script_sha256": script_hash,
        "analysis_source": str(snapshot.relative_to(root)), "bootstrap_repetitions": bootstrap,
        "bootstrap_master": BOOTSTRAP_MASTER, "bootstrap_namespace": BOOTSTRAP_NAMESPACE,
        "run_counts": counts, "ignored_incomplete_manifests": ignored,
        "input_manifests": {str(run["directory"].relative_to(root) / "run_manifest.json"): run["manifest_sha256"] for run in runs},
        "output_hashes": outputs, "figure_count": len(figure_manifests),
        "D2_confirmation_performed": False, "D3_structure_performed": False,
        "numerical_refits_are_new_graphs": False, "visual_inspection_completed": False,
        "software_versions": {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__,
                              "matplotlib": sys.modules["matplotlib"].__version__}}
    write(output / "analysis_audit.json", audit)
    for name, digest in outputs.items():
        if sha(output / name) != digest: raise ValueError("Analysis export changed during verification")
    write(root / "reports/stage3/analysis/latest.json", {"analysis_key": analysis_key,
        "report": str((output / "REPORT.md").relative_to(root)), "audit_sha256": sha(output / "analysis_audit.json")})
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--source-hash")
    parser.add_argument("--run-id", action="append")
    args = parser.parse_args()
    if args.bootstrap < 2: parser.error("At least two bootstrap replicates are required")
    print(run_analysis(args.root, bootstrap=args.bootstrap, source_hash=args.source_hash, run_ids=args.run_id))


if __name__ == "__main__":
    main()
