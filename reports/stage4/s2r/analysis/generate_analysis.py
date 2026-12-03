"""Independent, read-only S2r evidence tables and actual-data figures.

Run from any directory with --root pointing to IHR. Optional --r2-run must be
a closed run containing its artifact manifest and complete predeclared inputs.
Writes only below reports/stage4/s2r/analysis; imports no numerical solver code.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import platform

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image


METHODS = ("B1", "N1", "B3", "S2-ORACLE-W", "RE4-I", "RE4-ORACLE-W")
LABELS = {"B0": "B0 (legacy)", "B1": "B1", "N1": "N1", "B3": "B3", "S2-ORACLE-W": "O5", "RE4-I": "RE4-I", "RE4-ORACLE-W": "O4"}
COLORS = dict(zip(METHODS, ("#222222", "#0072B2", "#009E73", "#D55E00", "#7B3294", "#8C510A")))
MARKERS = dict(zip(METHODS, ("o", "s", "^", "D", "v", "P")))
TOL = 1e-6


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    return json.loads(path.read_text())


def rows(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def number(row, key, default=float("nan")):
    value = row.get(key)
    try:
        return float(value) if value not in (None, "") else default
    except (ValueError, TypeError):
        return default


def obj(row, key, default=None):
    value = row.get(key)
    if value in (None, ""):
        return default
    return json.loads(value) if isinstance(value, str) else value


def boolean(value):
    return value is True or (isinstance(value, str) and value.lower() == "true")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def write_csv(path, data):
    data = list(data)
    keys = sorted({key for row in data for key in row})
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, keys)
        writer.writeheader()
        for row in data:
            out = {}
            for key in keys:
                value = row.get(key)
                if isinstance(value, (dict, list, tuple, np.ndarray)):
                    value = json.dumps(np.asarray(value).tolist() if isinstance(value, np.ndarray) else value, sort_keys=True, allow_nan=False)
                elif isinstance(value, (float, np.floating)) and not math.isfinite(value):
                    value = None
                out[key] = value
            writer.writerow(out)


def export(fig, output, name, captions, caption):
    paths = []
    for suffix in ("png", "pdf"):
        path = output / (name + "." + suffix)
        fig.savefig(path, dpi=300, facecolor="white", transparent=False,
                    metadata={"Title": name, "Creator": "IHR independent S2r analysis"} if suffix == "pdf" else {"Description": caption})
        paths.append(path.name)
    plt.close(fig)
    captions[name] = {"caption_and_alt_text": caption, "files": paths}


def condition(row, key):
    value = obj(row, key, {})
    if value.get("condition_is_infinite"):
        return float("inf")
    return float(value.get("condition", value.get("condition_number", float("nan"))))


def make_r0(root, output, captions):
    base = root / "reports/stage4/s2r"
    raw = rows(base / "r0_cause_matrix.csv")
    summary = read(base / "r0_summary.json")
    if len(raw) != 2520 or len({r["graph_hash"] for r in raw}) != 360:
        raise ValueError("R0 must contain 360 historical graph units and 2520 main records")
    keyset = {(r["graph_hash"], r["method"]) for r in raw}
    if len(keyset) != 2520 or any(sum(r["method"] == m for r in raw) != 360 for m in ("B0", *METHODS)):
        raise ValueError("R0 graph/method denominator or uniqueness mismatch")
    method_table, stop_table, geometry_table = [], [], []
    for method in ("B0", *METHODS):
        selected = [r for r in raw if r["method"] == method]
        applicable = method != "B0"
        passed = sum(number(r, "canonical_KKT") <= TOL for r in selected) if applicable else None
        if passed != summary["methods"][method]["canonical_KKT_passed"]:
            raise ValueError("R0 independent KKT count differs from summary")
        method_table.append({"method": method, "planned": 360, "canonical_applicable": applicable,
                             "KKT_passed": passed, "KKT_failed": 360-passed if applicable else None,
                             "legacy_NA": 360 if not applicable else 0})
        for stop in (0, 1, 2, 3, 4, None):
            count = sum((None if not np.isfinite(number(r, "source_optimizer_status")) else int(number(r, "source_optimizer_status"))) == stop for r in selected)
            stop_table.append({"method": method, "source_status": "unreported" if stop is None else str(stop), "count": count, "planned": 360})
        if applicable:
            for row in selected:
                gn, full = obj(row, "H_GN_eigenvalues", []), obj(row, "H_full_eigenvalues", [])
                geometry_table.append({"graph_hash": row["graph_hash"], "method": method, "n": row["n"],
                    "tau": row["tau"], "true_b_EVAL_only": row["true_b_EVAL_only"], "replicate": row["replicate"],
                    "canonical_KKT": number(row, "canonical_KKT"), "J_condition": condition(row, "J_spectrum"),
                    "B_condition": condition(row, "B_spectrum"), "B_free_condition": condition(row, "B_free_spectrum"),
                    "J_condition_nonfinite": not np.isfinite(condition(row, "J_spectrum")),
                    "B_condition_nonfinite": not np.isfinite(condition(row, "B_spectrum")),
                    "GN_min_eigenvalue": min(gn) if gn else None, "full_Hessian_min_eigenvalue": min(full) if full else None,
                    "residual_curvature_relative": number(row, "residual_curvature_relative"),
                    "Hessian_step_sensitivity_relative": number(row, "Hessian_step_sensitivity"),
                    "Hessian_antisymmetry_relative": number(row, "Hessian_antisymmetry_relative"),
                    "Hessian_status": row["Hessian_status"], "Hessian_quality_warning": row["Hessian_quality_warning"]})
    write_csv(output / "R0_method_quality.csv", method_table)
    write_csv(output / "R0_optimizer_termination.csv", stop_table)
    write_csv(output / "R0_geometry_all_records.csv", geometry_table)
    hessian = [r for r in geometry_table if r["full_Hessian_min_eigenvalue"] is not None]
    if len(hessian) != 240 or len({r["graph_hash"] for r in hessian}) != 40:
        raise ValueError("R0 predeclared Hessian subset denominator mismatch")
    write_csv(output / "R0_Hessian_predeclared_240_fits.csv", hessian)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.6), layout="constrained")
    ax = axes[0, 0]
    labels = [LABELS[m] for m in ("B0", *METHODS)]
    passes = [r["KKT_passed"] or 0 for r in method_table]
    fails = [r["KKT_failed"] or 0 for r in method_table]
    x = np.arange(7)
    ax.bar(x, passes, color="#0072B2", label="Canonical KKT pass")
    ax.bar(x, fails, bottom=passes, color="#D55E00", hatch="//", label="Canonical KKT fail")
    ax.bar([0], [360], color="#BDBDBD", hatch="xx", label="N/A: legacy schema")
    for i, row in enumerate(method_table):
        ax.text(i, 366, "N/A" if row["KKT_passed"] is None else f'{row["KKT_passed"]}/360', ha="center", fontsize=9)
    ax.set(xticks=x, xticklabels=labels, ylabel="Historical fits (planned per method = 360)", ylim=(0, 400), title="A  Independent canonical KKT recomputation")
    ax.tick_params(axis="x", labelrotation=20)
    ax.legend(fontsize=8, loc="lower center", bbox_to_anchor=(.5, 1.02), ncol=3)
    ax.set_title("A  Independent canonical KKT recomputation", pad=38)
    ax = axes[0, 1]
    for method in METHODS:
        values = np.sort([number(r, "canonical_KKT") / TOL for r in raw if r["method"] == method])
        # Observed values are positive; no zero substitution or censoring.
        if np.any(values <= 0):
            raise ValueError("Unexpected zero KKT requires an explicit plotting policy")
        ax.step(values, np.arange(1, len(values)+1)/len(values), where="post", color=COLORS[method],
                linestyle=("-" if method in METHODS[:3] else "--"), label=LABELS[method])
    ax.axvline(1., color="#777777", linestyle=":", linewidth=1.)
    ax.set(xscale="log", xlabel="Canonical KKT residual / 1e-6 (log scale)", ylabel="Empirical cumulative fraction", ylim=(0, 1.02), title="B  All 2160 applicable saved outputs")
    ax.legend(fontsize=8, ncol=2)
    ax = axes[1, 0]
    stop_labels = {0: "nfev cap", 1: "gtol", 2: "ftol", 3: "xtol", 4: "ftol + xtol", None: "unreported"}
    stop_colors = ("#666666", "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#DDDDDD")
    bottom = np.zeros(6)
    for stop, color in zip(stop_labels, stop_colors):
        values = [next(r["count"] for r in stop_table if r["method"] == m and r["source_status"] == ("unreported" if stop is None else str(stop))) for m in METHODS]
        ax.bar(np.arange(6), values, bottom=bottom, label=stop_labels[stop], color=color, hatch="xx" if stop is None else None)
        bottom += values
    ax.set(xticks=np.arange(6), xticklabels=[LABELS[m] for m in METHODS], ylim=(0, 400), ylabel="Historical fits", title="C  Underlying selected-source termination")
    ax.legend(fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(.5, 1.02))
    ax.set_title("C  Underlying selected-source termination", pad=38)
    ax = axes[1, 1]
    diagnostic = []
    for row in raw:
        if row["method"] not in ("S2-ORACLE-W", "RE4-ORACLE-W"):
            continue
        key = "unreported" if not np.isfinite(number(row, "source_optimizer_status")) else str(int(number(row, "source_optimizer_status")))
        diagnostic.append({"method": row["method"], "source_status": key, "KKT_failed": number(row, "canonical_KKT") > TOL})
    groups = [(method, stop) for method in ("S2-ORACLE-W", "RE4-ORACLE-W") for stop in ("0", "1", "2", "3", "4", "unreported")]
    counts = [sum(d["method"] == m and d["source_status"] == s for d in diagnostic) for m, s in groups]
    failed = [sum(d["method"] == m and d["source_status"] == s and d["KKT_failed"] for d in diagnostic) for m, s in groups]
    selected_groups = [(g, c, f) for g, c, f in zip(groups, counts, failed) if c]
    labels = [f'{LABELS[m]}\n{stop_labels[None if s == "unreported" else int(s)]}' for (m, s), c, f in selected_groups]
    ax.bar(np.arange(len(labels)), [f for g, c, f in selected_groups], color="#D55E00", hatch="//")
    ax.bar(np.arange(len(labels)), [c-f for g, c, f in selected_groups], bottom=[f for g, c, f in selected_groups], color="#0072B2")
    ax.set(xticks=np.arange(len(labels)), xticklabels=labels, ylabel="Historical fits", title="D  Oracle-source stops: failure and pass counts")
    ax.tick_params(axis="x", labelsize=8)
    caption = "R0 read-only historical audit: 360 graphs, seven methods, 2520 outputs. B0's canonical KKT is N/A because its schema/coordinates differ. Panels A/B retain all 2160 applicable outputs. Panel C traces underlying selected-source optimizer stops; an internal success is not a canonical KKT pass. In D orange hatching means KKT failure and blue means pass. CDF uses actual positive residuals without clipping. No new fits or independent performance samples are shown."
    fig.suptitle("F1  Historical numerical quality and optimizer termination", fontsize=15)
    export(fig, output, "F1_R0_KKT_termination", captions, caption)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.6), layout="constrained")
    for method in METHODS:
        subset = [r for r in geometry_table if r["method"] == method]
        finite = [r for r in subset if np.isfinite(r["J_condition"]) and np.isfinite(r["B_condition"])]
        axes[0, 0].scatter([r["J_condition"] for r in finite], [r["B_condition"] for r in finite],
                           s=13, alpha=.55, color=COLORS[method], marker=MARKERS[method], label=LABELS[method])
        subh = [r for r in hessian if r["method"] == method]
        axes[0, 1].scatter([r["GN_min_eigenvalue"] for r in subh], [r["full_Hessian_min_eigenvalue"] for r in subh],
                           s=22, alpha=.7, color=COLORS[method], marker=MARKERS[method])
        axes[1, 0].scatter([r["residual_curvature_relative"] for r in subh], [r["canonical_KKT"] / TOL for r in subh],
                           s=22, alpha=.7, color=COLORS[method], marker=MARKERS[method])
        axes[1, 1].scatter([r["Hessian_step_sensitivity_relative"] for r in subh], [r["Hessian_antisymmetry_relative"] for r in subh],
                           s=22, alpha=.7, color=COLORS[method], marker=MARKERS[method])
    ax = axes[0, 0]
    finite_values = [r[k] for r in geometry_table for k in ("J_condition", "B_condition") if np.isfinite(r[k])]
    lo, hi = min(finite_values), max(finite_values)
    ax.plot([lo, hi], [lo, hi], ":", color="#777777", linewidth=1)
    ax.set(xscale="log", yscale="log", xlabel="Condition number of standardized J (log)", ylabel="Condition number of R J (log)", title="A  Whitening changes local parameter geometry")
    ax.legend(fontsize=8, ncol=2)
    axes[0, 1].axhline(0., color="#777777", linestyle=":")
    axes[0, 1].set(xscale="log", yscale="symlog", xlabel="Smallest GN eigenvalue (log)", ylabel="Smallest full Hessian eigenvalue (symlog)", title="B  Local Hessian: 240 predeclared fit points")
    axes[0, 1].set_yscale("symlog", linthresh=1e-4)
    axes[1, 0].axhline(1., color="#777777", linestyle=":")
    axes[1, 0].set(xscale="log", yscale="log", xlabel="Relative residual curvature term (log)", ylabel="Canonical KKT residual / 1e-6 (log)", title="C  Association does not identify a cause")
    axes[1, 1].set(xscale="log", yscale="log", xlabel="Hessian step sensitivity, relative (log)", ylabel="Raw antisymmetry, relative (log)", title="D  Feasible FD stencil stability")
    warnings = [r for r in hessian if r["Hessian_quality_warning"]]
    axes[0, 1].scatter([r["GN_min_eigenvalue"] for r in warnings], [r["full_Hessian_min_eigenvalue"] for r in warnings],
                       facecolors="none", edgecolors="black", s=110, linewidths=1.2)
    axes[1, 0].scatter([r["residual_curvature_relative"] for r in warnings], [r["canonical_KKT"] / TOL for r in warnings],
                       facecolors="none", edgecolors="black", s=110, linewidths=1.2)
    axes[1, 1].scatter([r["Hessian_step_sensitivity_relative"] for r in warnings], [r["Hessian_antisymmetry_relative"] for r in warnings],
                       facecolors="none", edgecolors="black", s=110, linewidths=1.2, label="Saved stability warning")
    axes[1, 1].legend(fontsize=8)
    fig.suptitle("F2  Whitening, residual curvature and finite-difference stability", fontsize=15)
    caption = "R0 actual saved-array geometry: panel A includes 2160 applicable fits; nonfinite spectra, if present, remain explicit in the CSV and are omitted only from log coordinates. Panels B–D use the predeclared 40-graph/240-fit Hessian subset, Q128 and relative steps 1e-4/5e-5. Panel B uses a symmetric log y-axis with linear region +/-1e-4. Black rings in B–D mark the three saved stencil-stability warnings. The sole negative Hessian minimum occurs at a warning point (O5, n100, rep2), with large step/antisymmetry sensitivity; it is not reliable evidence of negative curvature or a saddle. No local spectrum certifies region-wide convexity or a parameter-error bound, and no association establishes a causal failure mechanism. Q256 was not run."
    export(fig, output, "F2_R0_geometry_Hessian", captions, caption)
    return {"R0_rows": len(raw), "R0_graphs": 360, "R0_canonical_applicable": 2160,
            "R0_Hessian_fits": 240, "R0_Hessian_graphs": 40, "R0_Hessian_warnings": len(warnings),
            "R0_negative_Hessian_minima": sum(r["full_Hessian_min_eigenvalue"] < 0 for r in hessian),
            "R0_negative_Hessian_minima_without_stability_warning": sum(r["full_Hessian_min_eigenvalue"] < 0 and not r["Hessian_quality_warning"] for r in hessian),
            "R0_nonfinite_condition_records": sum(not np.isfinite(r["J_condition"]) or not np.isfinite(r["B_condition"]) for r in geometry_table),
            "R0_KKT_counts_independently_agree": True, "new_fits_generated_by_analysis": 0}


def load_r2(root, directory):
    index = read(directory / "artifact_manifest.json")
    checked = {}
    for name, expected in index.items():
        path = directory / name
        if not path.resolve().is_relative_to(directory.resolve()) or sha(path) != expected:
            raise ValueError(f"Closed R2 artifact hash mismatch: {name}")
        checked[name] = expected
    plan = read(directory / "run_plan.json")
    if plan["historical_graphs"] != 60 or plan["planned_main_fits"] != 360:
        raise ValueError("Unexpected R2 planned denominator")
    data = read(directory / "fit_rows.json.gz")
    mechanism = read(directory / "mechanism_rows.json.gz")
    old, inputs = [], []
    for source in plan["inputs"]:
        path = Path(source["path"])
        if sha(path) != source["sha256"]:
            raise ValueError("Old input checkpoint hash mismatch")
        original = read(path)
        old.extend(original["rows"])
        inputs.append((source, original))
    oldmap = {(r["graph_hash"], r["method"]): r for r in old}
    newmap = {(r["graph_hash"], r["method"]): r for r in data}
    if len(newmap) != len(data) or len(oldmap) != len(old):
        raise ValueError("Duplicate new/old graph-method rows")
    expected = {(source["graph_hash"], method) for source, original in inputs for method in METHODS}
    if set(newmap) - expected:
        raise ValueError("Unexpected R2 graph/method output")
    missing = expected - set(newmap)
    for h, method in missing:
        prior = oldmap[h, method]
        newmap[h, method] = {**{k: prior[k] for k in ("graph_hash", "scenario_id", "n", "replicate", "true_b", "true_tau")},
                            "method": method, "legal_output": False, "absent_result_record": True,
                            "fit_status": "unknown_missing_planned_record"}
    return plan, list(newmap.values()), mechanism, oldmap, inputs, checked, len(missing)


def validate_r2(directory, data, mechanism, oldmap, inputs):
    # Independent equations, rather than importing the solver or its checks.
    checkpoints, fit_objects, identities, qualities = {}, {}, [], []
    maxq, maxg, maxk = 0., 0., 0.
    inputmap = {source["graph_hash"]: original for source, original in inputs}
    moment_indices = {"RE3": [0, 1, 2], "RE4": [0, 1, 2, 3],
                      "EXT3-C10": [0, 4, 7], "EXT5-C10": [0, 4, 5, 2, 7]}
    canonical_scales = np.array([7., 70., 5., 1000., 1., 1., 5., 5., 5.])
    old_q128_confirmed = 0
    lower, upper = np.array([-8., 0., 0.]), np.array([5., 6.25, 4.])
    for row in data:
        key = (row["graph_hash"], row["method"])
        if row.get("absent_result_record"):
            qualities.append({"graph_hash": key[0], "method": key[1], "legal_quality": False, "kkt_quality": False,
                              "audit_quality": False, "budget_quality": None, "joint_quality": False, "missing_record": True})
            continue
        path = Path(row["checkpoint"])
        if sha(path) != row["checkpoint_sha256"]:
            raise ValueError("Main checkpoint differs from saved output row")
        payload = read(path)
        fit = payload["fit"]
        original = inputmap[row["graph_hash"]]
        oldfit = original["fits"][row["method"]]
        if payload["source_sha256"] != row["source_sha256"] or payload["weight_hash"] != row["weight_hash"]:
            raise ValueError("New checkpoint source/weight lineage differs from output table")
        if fit.get("weight") is not None:
            if not np.array_equal(fit["weight"], oldfit["weight"]) or fit["moment_set"] != oldfit["moment_set"]:
                raise ValueError("Old/new fixed numerical target changed")
            ix = moment_indices[fit["moment_set"]]
            if not np.array_equal(fit["moment_scales"], canonical_scales[ix]) or not np.array_equal(fit["observed_moments"], np.asarray(original["observed_moments_recomputed_from_G"])[ix]):
                raise ValueError("Old/new moment indices, scales or observed moments changed")
        old_candidates = [candidate for candidate in oldfit["candidates"] if candidate["Q"] == 128 and np.array_equal(candidate["theta"], oldfit["theta"])]
        if not old_candidates or old_candidates[0]["objective"] != oldfit["objective"]:
            raise ValueError("Old Q128 same-point target was not confirmed")
        old_q128_confirmed += 1
        checkpoints[str(path)] = row["checkpoint_sha256"]
        fit_objects[key] = fit
        theta = np.asarray(fit["theta"], dtype=float) if fit.get("theta") is not None else None
        estimate = fit.get("estimate") or {}
        estimate_values = [estimate.get(k) for k in ("c", "v", "b")]
        defined = all(value is not None and np.isfinite(value) for value in estimate_values)
        legal = bool(defined and theta is not None and theta.shape == (3,) and np.all(np.isfinite(theta))
                     and np.all(theta >= lower) and np.all(theta <= upper)
                     and np.allclose(theta, estimate_values, rtol=0., atol=1e-12))
        kkt = False
        if legal and fit.get("scaled_residual") is not None and fit.get("population_jacobian") is not None:
            r = np.asarray(fit["scaled_residual"], float)
            j = np.asarray(fit["population_jacobian"], float) / np.asarray(fit["moment_scales"], float)[:, None]
            w = np.asarray(fit["weight"], float)
            q = sum(r[i] * w[i, k] * r[k] for i in range(len(r)) for k in range(len(r)))
            gradient = np.array([-2 * sum(j[i, a] * w[i, k] * r[k] for i in range(len(r)) for k in range(len(r))) for a in range(3)])
            mapping = theta - np.minimum(np.maximum(theta - gradient, lower), upper)
            norm = float(np.max(np.abs(mapping)))
            kkt = norm <= TOL
            maxq = max(maxq, abs(q - fit["objective"]))
            maxg = max(maxg, float(np.max(np.abs(gradient - np.asarray(fit["gradient_full"])))))
            maxk = max(maxk, abs(norm - fit["kkt"]["projected_gradient_inf"]))
            if not np.isclose(q, row["objective"], rtol=1e-10, atol=1e-10) or not np.isclose(norm, row["kkt_projected_gradient"], rtol=1e-6, atol=1e-9):
                raise ValueError("Independent canonical saved-array recomputation mismatch")
        resources, audit = fit.get("resources") or {}, fit.get("quadrature_audit") or {}
        known = all(resources.get(k) is not None for k in ("wall_seconds", "time_limit", "population_calls", "max_population_calls"))
        budget = resources["wall_seconds"] <= resources["time_limit"] and resources["population_calls"] <= resources["max_population_calls"] if known else None
        complete = bool(audit.get("complete") and fit.get("canonical_order") == 128)
        conflict = bool(audit.get("integration_uncertain") or audit.get("serious_integration_conflict"))
        joint = bool(legal and kkt and complete and budget is True and not conflict)
        for name, value in (("legal_quality", legal), ("kkt_quality", kkt), ("audit_quality", complete), ("budget_quality", budget), ("joint_quality", joint)):
            if row.get(name) != value:
                raise ValueError(f"Independent quality flag mismatch: {key} {name}")
        qualities.append({"graph_hash": key[0], "method": key[1], "legal_quality": legal, "kkt_quality": kkt,
                          "audit_quality": complete, "budget_quality": budget, "joint_quality": joint, "missing_record": False})
        prior = oldmap[key]
        if legal and prior["legal_output"]:
            eo, en = prior["b_hat"] - row["true_b"], row["b_hat"] - row["true_b"]
            db = row["b_hat"] - prior["b_hat"]
            sq = en * en - eo * eo
            expansion = 2 * eo * db + db * db
            if abs(sq - expansion) > 1e-10 or abs(abs(en) - abs(eo)) > abs(db) + 1e-12:
                raise ValueError("Independent paired identity fails")
            identities.append({"graph_hash": key[0], "method": key[1], "n": row["n"], "scenario_id": row["scenario_id"],
                               "old_error": eo, "new_error": en, "delta_b": db, "old_Q": prior["objective"], "new_Q": row["objective"],
                               "delta_Q": row["objective"] - prior["objective"], "absolute_loss_change": abs(en) - abs(eo),
                               "squared_loss_change": sq, "identity_error": sq - expansion,
                               "abs_loss_change_bound": abs(db), "squared_loss_box_bound": 8 * abs(db),
                               "old_KKT_pass": prior.get("kkt_status") == "ok", "new_KKT_pass": kkt, "new_joint_quality": joint})
    # The scheduled reference matrix is 2 n x 5 prefix graphs x 2 Oracle targets x 4 routes.
    if len(mechanism) != 80 or len({(r["graph_hash"], r["method"], r["kind"]) for r in mechanism}) != 80:
        raise ValueError("R2 mechanism matrix is not the predeclared 80 records")
    for row in mechanism:
        path = Path(row["checkpoint"])
        if sha(path) != row["checkpoint_sha256"]:
            raise ValueError("Mechanism checkpoint checksum mismatch")
        checkpoints[str(path)] = row["checkpoint_sha256"]
    return qualities, identities, fit_objects, checkpoints, {"canonical_Q_max_abs_recompute_error": maxq,
            "canonical_gradient_max_abs_recompute_error": maxg, "canonical_KKT_max_abs_recompute_error": maxk,
            "main_checkpoints_recomputed": len(fit_objects), "mechanism_records": len(mechanism),
            "old_final_Q128_same_point_objective_confirmed": old_q128_confirmed,
            "old_new_weights_moments_scales_observations_unchanged": True}


def make_r2(root, directory, output, captions):
    plan, data, mechanism, oldmap, inputs, checked, missing = load_r2(root, directory)
    qualities, identities, fits, checkpoints, audit = validate_r2(directory, data, mechanism, oldmap, inputs)
    qmap = {(r["graph_hash"], r["method"]): r for r in qualities}
    nmap = {(r["graph_hash"], r["method"]): r for r in data}
    write_csv(output / "R2_independent_quality_all_360_planned.csv", qualities)
    write_csv(output / "R2_independent_displacement_all_defined.csv", identities)
    write_csv(output / "R2_main_records_all_360_planned.csv", data)
    write_json(output / "R2_verified_checkpoint_hashes.json", checkpoints)
    # Reconstruct the frozen final rule. A passed tied point does not authorize
    # replacing the actual published selected output.
    tie_rows, stop_rows, tie_summary = [], [], {}
    center = np.array([0., 1., .5])  # original frozen public tie_center
    for row in data:
        fit = fits.get((row["graph_hash"], row["method"]), {})
        pool = [r for r in fit.get("candidates", []) if r.get("Q") == 128]
        if not pool:
            continue
        minimum = min(r["objective"] for r in pool)
        tied = [r for r in pool if r["objective"] <= minimum + 1e-10]
        selected = min(tied, key=lambda r: (np.linalg.norm(np.asarray(r["theta"]) - center), tuple(r["theta"])))
        if not np.array_equal(selected["theta"], fit["theta"]):
            raise ValueError("Independent original-center tie selection differs")
        passed = []
        for candidate in tied:
            theta, gradient = np.asarray(candidate["theta"]), np.asarray(candidate["gradient_full"])
            mapping = theta - np.clip(theta - gradient, [-8., 0., 0.], [5., 6.25, 4.])
            if np.max(abs(mapping)) <= TOL:
                passed.append(candidate)
        exists = bool(passed)
        failure_despite_pass = not qmap[row["graph_hash"], row["method"]]["kkt_quality"] and exists
        if exists != fit.get("tied_KKT_pass_exists") or failure_despite_pass != fit.get("chosen_failed_despite_tied_pass"):
            raise ValueError("Independent passed-tie diagnostic differs")
        tie_rows.append({"graph_hash": row["graph_hash"], "method": row["method"], "n": row["n"], "replicate": row["replicate"],
                         "Q128_pool_count": len(pool), "tie_count": len(tied), "tie_tolerance": 1e-10,
                         "tie_center": center, "selected_theta": fit["theta"], "selected_KKT_pass": qmap[row["graph_hash"], row["method"]]["kkt_quality"],
                         "passed_tie_exists": exists, "selected_failed_despite_passed_tie": failure_despite_pass,
                         "selected_Q_minus_pool_min": fit["objective"] - minimum,
                         "same_Q128_W_all_candidates": True, "published_output_replaced_by_analysis": False})
        for i, polish in enumerate(fit.get("polish_runs", [])):
            stop_rows.append({"graph_hash": row["graph_hash"], "method": row["method"], "n": row["n"],
                              "replicate": row["replicate"], "polish_run_index": i, "stop_reason": polish["stop_reason"],
                              "final_selected_KKT_pass": qmap[row["graph_hash"], row["method"]]["kkt_quality"]})
    for method in METHODS:
        group = [r for r in tie_rows if r["method"] == method]
        tie_summary[method] = {"planned": 60, "reconstructed_candidate_pools": len(group),
                              "selected_KKT_failed": sum(not r["selected_KKT_pass"] for r in group),
                              "selected_failed_despite_passed_tie": sum(r["selected_failed_despite_passed_tie"] for r in group),
                              "polish_stop_counts": dict(Counter(r["stop_reason"] for r in stop_rows if r["method"] == method))}
    write_csv(output / "R2_independent_tie_selection_all_360.csv", tie_rows)
    write_csv(output / "R2_polish_stop_rows.csv", stop_rows)
    write_json(output / "R2_tie_and_polish_mechanism_summary.json", tie_summary)
    bootstrap = read(directory / "paired_bootstrap.json.gz")
    published = read(directory / "paired_comparisons.json.gz")
    risk, compare, maxci = [], [], 0.
    for sid in sorted(bootstrap):
        hashes = bootstrap[sid]["graph_hashes"]
        if len(hashes) != 30 or len(set(hashes)) != 30:
            raise ValueError("Bootstrap graph planned denominator differs from 30")
        ix = np.asarray(bootstrap[sid]["indices"], dtype=int)
        if ix.shape != (2000, 30) or np.any(ix < 0) or np.any(ix >= 30):
            raise ValueError("Invalid predeclared whole-graph bootstrap indices")
        for method in METHODS:
            records = [nmap[h, method] for h in hashes]
            defined = [r for r in records if r.get("legal_output") and r.get("b_hat") is not None]
            b0, n = records[0]["true_b"], records[0]["n"]
            errors = np.array([r["b_hat"] - r["true_b"] for r in defined])
            missing_n = 30 - len(defined)
            maxloss = max(abs(b0), abs(4 - b0))
            risk.append({"scenario_id": sid, "n": n, "method": method, "planned": 30, "defined": len(defined), "failed": missing_n,
                         "MAE": float(np.mean(abs(errors))) if not missing_n else None,
                         "MSE": float(np.mean(errors ** 2)) if not missing_n else None,
                         "MAE_lower": float(np.sum(abs(errors)) / 30), "MAE_upper": float((np.sum(abs(errors)) + missing_n * maxloss) / 30),
                         "MSE_lower": float(np.sum(errors ** 2) / 30), "MSE_upper": float((np.sum(errors ** 2) + missing_n * maxloss ** 2) / 30),
                         **{k: sum(qmap[h, method][k] is True for h in hashes) for k in ("legal_quality", "kkt_quality", "audit_quality", "budget_quality", "joint_quality")}})
            if missing_n:
                continue
            new = np.array([nmap[h, method]["b_hat"] - b0 for h in hashes])
            prior = np.array([oldmap[h, method]["b_hat"] - b0 for h in hashes])
            db = new - prior
            b1 = np.array([nmap[h, "B1"]["b_hat"] - b0 if nmap[h, "B1"].get("legal_output") and nmap[h, "B1"].get("b_hat") is not None else np.nan for h in hashes])
            for comparison, base in (("new_minus_old_same_method", prior), ("repaired_vs_repaired_B1", b1),
                                     ("repaired_vs_historical_B0", np.array([oldmap[h, "B0"]["b_hat"] - b0 for h in hashes]))):
                if comparison == "repaired_vs_repaired_B1" and method == "B1":
                    continue
                if not np.all(np.isfinite(base)):
                    continue
                mae, mse = np.abs(new) - np.abs(base), new ** 2 - base ** 2
                ci = np.quantile(np.mean(mae[ix], axis=1), [.025, .975])
                ci_sq = np.quantile(np.mean(mse[ix], axis=1), [.025, .975])
                entry = {"scenario_id": sid, "n": n, "method": method, "comparison": comparison, "planned": 30, "defined": 30,
                         "MAE_difference": float(np.mean(mae)), "MSE_difference": float(np.mean(mse)),
                         "MAE_CI95_lower": float(ci[0]), "MAE_CI95_upper": float(ci[1]),
                         "MSE_CI95_lower": float(ci_sq[0]), "MSE_CI95_upper": float(ci_sq[1]),
                         "conditional_on_frozen_CAL_source": True}
                matches = [r for r in published if r["scenario_id"] == sid and r["method"] == method and r["comparison"] == comparison]
                if len(matches) != 1:
                    raise ValueError("Published paired comparison is missing/duplicated")
                expected = matches[0]
                error = max(abs(entry["MAE_difference"] - expected["MAE_difference"]), abs(entry["MSE_difference"] - expected["MSE_difference"]),
                            float(np.max(abs(ci - expected["MAE_difference_CI95"]))), float(np.max(abs(ci_sq - expected["MSE_difference_CI95"]))))
                maxci = max(maxci, error)
                if error > 1e-10:
                    raise ValueError("Independent whole-graph conditional bootstrap disagrees")
                if comparison == "new_minus_old_same_method":
                    mae_bound = float(np.mean(abs(db)))
                    mse_bound = float(2 * np.sqrt(np.mean(prior ** 2) * np.mean(db ** 2)) + np.mean(db ** 2))
                    if abs(entry["MAE_difference"]) > mae_bound + 1e-12 or abs(entry["MSE_difference"]) > mse_bound + 1e-12:
                        raise ValueError("Finite-sample displacement mean bounds failed")
                    entry.update(MAE_displacement_bound=mae_bound, MSE_displacement_bound=mse_bound,
                                 median_abs_delta_b=float(np.median(abs(db))), p90_abs_delta_b=float(np.quantile(abs(db), .9)))
                compare.append(entry)
    write_csv(output / "R2_independent_full_denominator_risk.csv", risk)
    write_csv(output / "R2_independent_paired_bootstrap_and_bounds.csv", compare)
    # F3: deterministic prefix graphs; display evaluated callbacks, not an invented accepted path.
    fig, axes = plt.subplots(2, 4, figsize=(15, 7), layout="constrained")
    trace_rows = []
    selected = [r for r in data if r["method"] in ("S2-ORACLE-W", "RE4-ORACLE-W") and r["replicate"] == 0]
    selected.sort(key=lambda r: (r["n"], r["method"]))
    for column, row in enumerate(selected):
        fit = fits.get((row["graph_hash"], row["method"]), {})
        traces = [t for t in fit.get("polish_trace", []) if t.get("algorithm") == "population_evaluation"]
        if not traces:
            for ax in axes[:, column]:
                ax.text(.5, .5, "No polish evaluation\nrecorded", ha="center", va="center", transform=ax.transAxes)
        else:
            qvalues = np.array([t["objective"] for t in traces])
            kvalues = []
            for i, t in enumerate(traces):
                theta, grad = np.array(t["theta"]), np.array(t["gradient_full"])
                norm = float(np.max(abs(theta - np.clip(theta - grad, [-8., 0., 0.], [5., 6.25, 4.]))))
                kvalues.append(norm)
                trace_rows.append({"graph_hash": row["graph_hash"], "method": row["method"], "n": row["n"], "replicate": 0,
                                   "callback_index": i, "objective": t["objective"], "canonical_KKT": norm,
                                   "source": t.get("source"), "scope": "all_evaluated_callbacks_not_accepted_steps"})
            axes[0, column].scatter(np.arange(len(traces)), qvalues - min(qvalues), s=15, color=COLORS[row["method"]], marker=MARKERS[row["method"]])
            if max(qvalues) - min(qvalues) < 1e-12:
                axes[0, column].set_yscale("linear")
                axes[0, column].ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
            else:
                axes[0, column].set_yscale("symlog", linthresh=1e-12)
            axes[0, column].set_ylim(bottom=0.)
            axes[1, column].scatter(np.arange(len(traces)), kvalues, s=15, color=COLORS[row["method"]], marker=MARKERS[row["method"]])
            axes[1, column].set_yscale("symlog", linthresh=1e-12)
            axes[1, column].axhline(TOL, color="black", linestyle=":")
        axes[0, column].set_title(f'{LABELS[row["method"]]}, n={row["n"]}, rep=0')
        axes[0, column].set_ylabel("Q128 - minimum evaluated Q")
        axes[1, column].set(xlabel="Recorded polish callback index", ylabel="Canonical KKT residual (symlog)")
    fig.suptitle("F3  Actual polish callbacks on predeclared first graphs", fontsize=15)
    export(fig, output, "F3_R2_actual_polish_callbacks", captions,
           "Actual R2 polish evaluations for rep=0 of O5/O4 at each n; these four graphs are a fixed illustrative prefix, not an error-selected sample. Points include trial and repeated fun/J callbacks and must not be read as accepted monotone iterates. Q offsets use the minimum actually evaluated point for that trace. Q-offset axes are linear when the full range lies below 1e-12 and otherwise symlog with linear region +/-1e-12; KKT axes are symlog with the same linear region and dashed threshold 1e-6. Empty panels explicitly mean no polish callbacks were recorded. Displaying a passed callback does not replace the frozen final candidate-selection output.")
    write_csv(output / "R2_F3_actual_callback_trace.csv", trace_rows)
    # F4: full-denominator quality and the 20 predeclared same-target REF comparisons.
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), layout="constrained")
    xticks = np.arange(6)
    oldpass = [sum(oldmap[h, method].get("kkt_status") == "ok" for h, m in nmap if m == method) for method in METHODS]
    newpass = [sum(r["kkt_quality"] for r in qualities if r["method"] == method) for method in METHODS]
    joint = [sum(r["joint_quality"] for r in qualities if r["method"] == method) for method in METHODS]
    for offset, values, label, color, hatch in ((-.25, oldpass, "Old KKT pass", "#999999", None), (0., newpass, "New KKT pass", "#0072B2", None), (.25, joint, "New joint quality", "#009E73", "//")):
        axes[0, 0].bar(xticks + offset, values, width=.24, label=label, color=color, hatch=hatch)
    axes[0, 0].set(xticks=xticks, xticklabels=[LABELS[m] for m in METHODS], ylim=(0, 65), ylabel="Fits / planned 60 per method", title="A  Complete planned denominators")
    axes[0, 0].legend(fontsize=8)
    transitions = []
    for method in METHODS:
        for oldstate, newstate in ((False, True), (True, True), (False, False), (True, False)):
            count = sum((oldmap[h, method].get("kkt_status") == "ok") == oldstate and qmap[h, method]["kkt_quality"] == newstate for h, m in nmap if m == method)
            transitions.append({"method": method, "old_KKT_pass": oldstate, "new_KKT_pass": newstate, "count": count, "planned": 60})
    bottom = np.zeros(6)
    for oldstate, newstate, color, hatch in ((False, True, "#009E73", None), (True, True, "#0072B2", None), (False, False, "#D55E00", "//"), (True, False, "#CC79A7", "xx")):
        values = [next(r["count"] for r in transitions if r["method"] == m and r["old_KKT_pass"] == oldstate and r["new_KKT_pass"] == newstate) for m in METHODS]
        axes[0, 1].bar(xticks, values, bottom=bottom, label=f'{"pass" if oldstate else "fail"} -> {"pass" if newstate else "fail"}', color=color, hatch=hatch)
        bottom += values
    axes[0, 1].set(xticks=xticks, xticklabels=[LABELS[m] for m in METHODS], ylim=(0, 65), ylabel="Fits / planned 60", title="B  Same-graph KKT transitions")
    axes[0, 1].legend(fontsize=8, ncol=2, loc="lower center", bbox_to_anchor=(.5, 1.02))
    axes[0, 1].set_title("B  Same-graph KKT transitions", pad=38)
    references = []
    for row in mechanism:
        if row["kind"] != "REF":
            continue
        main = nmap[row["graph_hash"], row["method"]]
        valid = row.get("legal_output") and main.get("legal_output")
        references.append({"graph_hash": row["graph_hash"], "n": row["n"], "method": row["method"], "replicate": row["replicate"],
                           "planned_reference": True, "defined": valid, "REF_KKT_pass": row.get("kkt_status") == "ok",
                           "new_minus_REF_Q": main["objective"] - row["objective"] if valid else None,
                           "new_minus_REF_b": main["b_hat"] - row["b_hat"] if valid else None,
                           "global_reference_certified": False})
    groups = [(n, m) for n in (100, 300) for m in ("S2-ORACLE-W", "RE4-ORACLE-W")]
    for group_index, (n, method) in enumerate(groups):
        subset = [r for r in references if r["n"] == n and r["method"] == method and r["defined"]]
        for r in subset:
            marker = "o" if r["REF_KKT_pass"] else "x"
            xpos = group_index + (r["replicate"] - 2) * .06
            axes[1, 0].scatter(xpos, r["new_minus_REF_Q"], color=COLORS[method], marker=marker, s=35)
            axes[1, 1].scatter(xpos, r["new_minus_REF_b"], color=COLORS[method], marker=marker, s=35)
    for ax, label in ((axes[1, 0], "Q128(new) - Q128(REF)"), (axes[1, 1], "b(new) - b(REF)")):
        ax.axhline(0., color="#777777", linestyle=":")
        ax.set(xticks=np.arange(4), xticklabels=[f'{LABELS[m]}\nn={n}' for n, m in groups], ylabel=label, yscale="symlog")
    axes[1, 0].set_yscale("linear")
    axes[1, 0].ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
    axes[1, 1].set_yscale("symlog", linthresh=1e-6)
    axes[1, 0].set_title("C  Same-W/Q128 empirical REF gap (20 planned)")
    axes[1, 1].set_title("D  Parameter displacement; REF is not a bound")
    fig.suptitle("F4  Historical repair quality and independent numerical references", fontsize=15)
    export(fig, output, "F4_R2_quality_and_REF", captions,
           "R2 historical repair, all 60 graph units and 360 planned main outputs; legal approximate outputs are retained in statistics. A separates old/new first-order KKT from new joint quality (legal Q128, KKT, complete audit, no severe integration conflict, measured budget). B preserves all four paired transitions. C/D use the 20 predeclared O5/O4 high-budget REF fits on the first five graphs per n. Circle=REF KKT pass, x=REF KKT failure; missing references remain in the CSV. Q gaps use a linear scientific scale; the signed b axis uses symlog with linear region +/-1e-6. REF is an empirical same-objective comparison, not a global optimum or certified error bound. B0 quality schema remains N/A.")
    write_csv(output / "R2_KKT_transitions.csv", transitions)
    write_csv(output / "R2_predeclared_REF_differences.csv", references)
    # F5: deterministic displacement controls, separate from conditional bootstrap inference.
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), layout="constrained")
    for method in METHODS:
        subset = [r for r in identities if r["method"] == method]
        axes[0, 0].scatter([r["old_error"] for r in subset], [r["delta_b"] for r in subset],
                           color=COLORS[method], marker=MARKERS[method], s=18, alpha=.65, label=LABELS[method])
        axes[0, 1].scatter([abs(r["delta_b"]) for r in subset], [abs(r["absolute_loss_change"]) for r in subset],
                           color=COLORS[method], marker=MARKERS[method], s=18, alpha=.65)
    axes[0, 0].axhline(0., color="#777777", linestyle=":")
    axes[0, 0].set(xlabel="Old b estimation error (EVAL only)", ylabel="Repaired b - old b (symlog)", title="A  Numerical displacement and old error")
    axes[0, 0].set_yscale("symlog", linthresh=1e-6)
    axes[0, 0].legend(fontsize=8, ncol=3)
    boundmax = max([abs(r["delta_b"]) for r in identities] + [1e-12])
    axes[0, 1].plot([0., boundmax], [0., boundmax], ":", color="black", label="Deterministic bound")
    axes[0, 1].set(xlabel="Absolute numerical displacement |delta b|", ylabel="Absolute change in absolute error", title="B  Equation 18, every defined graph pair")
    axes[0, 1].set_xscale("symlog", linthresh=1e-8)
    axes[0, 1].set_yscale("symlog", linthresh=1e-8)
    axes[0, 1].legend(fontsize=8)
    aggregate = {(r["n"], r["method"]): r for r in compare if r["comparison"] == "new_minus_old_same_method"}
    planned_groups = [(n, method) for n in (100, 300) for method in METHODS]
    for ax, loss in ((axes[1, 0], "MAE"), (axes[1, 1], "MSE")):
        for i, group in enumerate(planned_groups):
            r = aggregate.get(group)
            if r is None:
                ax.text(i, 0., "N/A", rotation=90, ha="center", va="bottom", fontsize=8)
                continue
            bound = r[loss + "_displacement_bound"]
            ax.plot([i, i], [-bound, bound], color="#BBBBBB", linewidth=5, solid_capstyle="butt")
            ax.scatter(i, r[loss + "_difference"], color=COLORS[r["method"]], marker=MARKERS[r["method"]], s=35, zorder=3)
        ax.axhline(0., color="black", linestyle=":")
        ax.set(xticks=np.arange(len(planned_groups)), xticklabels=[f'{LABELS[method]}\n{n}' for n, method in planned_groups],
               ylabel=f"New - old {loss}", title=f'{"C" if loss == "MAE" else "D"}  {loss} change and equation 19 bounds')
        ax.set_yscale("symlog", linthresh=1e-7)
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("F5  Numerical displacement and finite-sample loss identities", fontsize=15)
    export(fig, output, "F5_R2_displacement_risk_bounds", captions,
           "R2 post-fit EVAL analysis on the same historical graphs: A relates signed numerical displacement to the old estimation error, without feeding truth into optimization. B verifies the per-graph triangle inequality on every defined pair. C/D show new-minus-old MAE/MSE as colored markers and the finite-sample deterministic +/- displacement bound as gray bars, not confidence intervals. All complete groups use planned n=30; missing-output sensitivity and conditional whole-graph bootstrap intervals are in the accompanying CSV. Symlog linear regions: A +/-1e-6, B +/-1e-8, C/D +/-1e-7. These identities need no independence or local convexity and do not imply that lower Q improves statistical error.")
    return {**audit, "R2_planned_graphs": 60, "R2_planned_main_fits": 360, "R2_explicit_records_missing": missing,
            "R2_full_planned_denominators_preserved": True, "R2_reference_planned": len(references),
            "R2_same_indices_bootstrap_max_difference": maxci, "R2_checkpoint_hashes_verified": len(checkpoints),
            "R2_independent_original_tie_rule_reconstructed": len(tie_rows),
            "R2_selected_failed_despite_passed_tie": {method: tie_summary[method]["selected_failed_despite_passed_tie"] for method in METHODS},
            "R2_closed_artifacts_verified": len(checked), "R2_figures_scope": "historical_same_graph_repair_not_independent_performance_confirmation"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--r2-run", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    base = root / "reports/stage4/s2r"
    inputs = {name: sha(base / name) for name in ("r0_cause_matrix.csv", "r0_summary.json", "r0_hessian_diagnostics.json")}
    source_hash = sha(Path(__file__))
    identity = {"analysis_source_sha256": source_hash, "R0_inputs": inputs}
    if args.r2_run:
        identity["R2_artifact_manifest_sha256"] = sha(args.r2_run / "artifact_manifest.json")
    runhash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    output = base / "analysis" / (("R0_R2_" if args.r2_run else "R0_") + runhash)
    output.mkdir(parents=True, exist_ok=False)
    # Preserve this exact script even if a later plotting revision is made.
    (output / "analysis_source.py").write_bytes(Path(__file__).read_bytes())
    captions = {}
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "savefig.facecolor": "white"}):
        checks = make_r0(root, output, captions)
        if args.r2_run:
            checks.update(make_r2(root, args.r2_run.resolve(), output, captions))
    write_json(output / "independent_analysis_validation.json", {"status": "passed", **checks,
                "R3_R4_R5_figures": "not_generated_no_executed_data", "numerical_source_modified": False})
    write_json(output / "figure_captions_and_alt_text.json", captions)
    metadata = {}
    for path in output.glob("*.png"):
        with Image.open(path) as image:
            metadata[path.name] = {"pixels": list(image.size), "mode": image.mode, "dpi": list(image.info.get("dpi", ())), "format": image.format}
    write_json(output / "export_metadata.json", metadata)
    (output / "README.md").write_text(
        "# Independent S2r evidence analysis\n\n"
        "All figures and tables are generated from actual closed records. Numerical source, freezes and historical evidence are read-only. "
        "R0 contains historical diagnostics; R2, when supplied, reuses 60 historical graphs and is not new independent statistical confirmation. "
        "No R3/R4/R5 or FGMM performance figure is generated without executed data.\n\n"
        "Underlying CSV tables, explicit captions/alt text, independent saved-array/paired calculations, and SHA256 provenance accompany the figures. "
        "General report figures, not a claim of journal compliance or full accessibility certification. "
        "The scientific-visualization skill supported evidence-preserving plots and export inspection; see the project's verified Scientific Agent Skills acknowledgement.\n")
    files = {str(path.relative_to(output)): sha(path) for path in sorted(output.rglob("*")) if path.is_file()}
    write_json(output / "artifact_manifest.json", {**identity, "output_files": files,
                "environment": {"Python": platform.python_version(), "NumPy": np.__version__, "Matplotlib": matplotlib.__version__},
                "source_script": str(Path(__file__).resolve()), "source_script_sha256": source_hash,
                "output_directory": str(output), "same_input_does_not_guarantee_byte_identical_PDF_metadata": True})
    write_json(base / "analysis/latest_analysis.json", {"output_directory": str(output),
        "artifact_manifest_sha256": sha(output / "artifact_manifest.json"),
        "analysis_source_sha256": source_hash, "includes_closed_R2": bool(args.r2_run)})
    print(output)


if __name__ == "__main__":
    main()
