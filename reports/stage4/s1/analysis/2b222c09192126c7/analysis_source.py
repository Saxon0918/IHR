#!/usr/bin/env python3
"""Read saved S1 evidence and export figures/tables; never generate research data.

Examples (after completed frozen runs exist)::
  python reports/stage4/s1/analyze_s1.py --root .
  python reports/stage4/s1/analyze_s1.py --root . --history-only

Every plotted value comes from a saved calibration/holdout artifact. This script
does not refit weights, recompute bootstrap intervals, truncate ratios, or read
holdout data to choose methods. Main displays are RAW/CF; all saved variants and
failure statuses remain in exported tables. General scientific exports are not
a claim of journal compliance or complete accessibility certification.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
from matplotlib.lines import Line2D


SETS = ("RE3", "RE4", "ABS3", "EXT3-C10", "EXT5-C05", "EXT5-C10", "EXT5-C20",
        "NEST-A", "NEST-C", "NEST-AC")
METHODS = ("RAW", "CF-COV")
COLORS = {"RAW": "#0072B2", "CF-COV": "#B34700"}
MARKERS = {"RAW": "o", "CF-COV": "s"}
LINES = {"RAW": "-", "CF-COV": "--"}
BOUNDARY_SETS = ("RE3", "EXT3-C10", "EXT5-C10", "EXT5-C20")
SET_COLORS = dict(zip(BOUNDARY_SETS, ("#444444", "#0072B2", "#B34700", "#865A96")))
SET_MARKERS = dict(zip(BOUNDARY_SETS, ("o", "s", "^", "D")))
STRAT_SOURCES = ("direct", "STRAT-PLUGIN", "STRAT-CORRECTED")
STRAT_COLORS = dict(zip(STRAT_SOURCES, ("#0072B2", "#B34700", "#166C47")))
STRAT_LINES = dict(zip(STRAT_SOURCES, ("-", "--", ":")))
SCALES = np.array([7., 70., 5., 1000., 1., 1., 5., 5., 5.])
MOMENT_LABELS = ("mu", "f2", "t", "f3", "A10", "A30", "C05", "C10", "C20")
STYLE = {"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
         "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
         "legend.fontsize": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
         "figure.facecolor": "white", "axes.facecolor": "white",
         "axes.spines.top": False, "axes.spines.right": False,
         "savefig.facecolor": "white"}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def finite(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else math.nan
    except (ValueError, TypeError):
        return math.nan


def truth(value):
    return value is True or str(value).lower() == "true"


def integer(value, default=0):
    value = finite(value)
    return int(value) if math.isfinite(value) else default


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def scenario_key(row):
    return integer(row.get("n")), finite(row.get("tau")), finite(row.get("b"))


def scenario_label(key):
    return f"n={key[0]}, tau={key[1]:g}, b={key[2]:g}"


def slug(key):
    return f"n{key[0]}_tau{key[1]:g}_b{key[2]:g}".replace(".", "p")


class Evidence:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.files = {}

    def record(self, path):
        path = Path(path).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        label = str(path.relative_to(self.root)) if path.is_relative_to(self.root) else str(path)
        self.files[label] = {"sha256": digest(path), "bytes": path.stat().st_size}
        return path

    def json(self, path):
        path = self.record(path)
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)

    def csv(self, path):
        path = self.record(path)
        with path.open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))


class Exports:
    def __init__(self, directory, evidence, dpi=300):
        self.directory = Path(directory)
        if self.directory.exists() and any(self.directory.iterdir()):
            raise FileExistsError(f"Preserve existing analysis; choose a new output: {self.directory}")
        self.directory.mkdir(parents=True, exist_ok=True)
        self.evidence, self.dpi, self.figures = evidence, int(dpi), []

    def json(self, name, data):
        path = self.directory/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(clean(data), indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
        return path

    def csv(self, name, rows):
        rows = list(rows)
        path = self.directory/name
        path.parent.mkdir(parents=True, exist_ok=True)
        fields = sorted({key for row in rows for key in row})
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fields, lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow({key: json.dumps(clean(value), ensure_ascii=False, allow_nan=False)
                    if isinstance(value, (dict, list, tuple, np.ndarray)) else value for key, value in row.items()})
        return path

    def figure(self, figure, name, rows, caption, alt):
        # Legends live outside the data area, including legends built from
        # proxy handles. Deduplicate across panels without dropping data.
        handles, labels = [], []
        for ax in figure.axes:
            existing = ax.get_legend()
            if existing is not None:
                for handle, text in zip(existing.legend_handles, existing.get_texts()):
                    label = text.get_text()
                    if label not in labels:
                        handles.append(handle); labels.append(label)
                existing.remove()
            if ax.get_yscale() in ("log", "symlog"):
                low, high = ax.dataLim.y0, ax.dataLim.y1
                # A positive point/CI plot need not inherit a large, empty
                # negative margin from a previously linear autoscale.
                # Genuine negative derivatives/cross terms/SEM endpoints stay.
                if math.isfinite(low) and math.isfinite(high) and 0 <= low <= high:
                    ax.set_ylim(0 if low == 0 else low/1.25, max(high*1.25, 1e-15))
        if handles:
            figure.legend(handles, labels, loc="outside lower center",
                          ncol=4 if len(handles)>8 else 3 if len(handles)>4 else 2,
                          fontsize=7 if len(handles)>4 else 8, frameon=False)
        base = self.directory/"figures"/name
        base.parent.mkdir(parents=True, exist_ok=True)
        table = self.csv(f"figures/{name}.csv", rows)
        cap = base.with_suffix(".caption.md")
        cap.write_text(f"{caption}\n\nAlt text: {alt}\n", encoding="utf-8")
        files = [table, cap]
        for extension in ("png", "pdf"):
            path = base.with_suffix("."+extension)
            metadata = {"Title": name, "Creator": "IHR S1 saved-evidence analysis",
                        "CreationDate": None, "ModDate": None} if extension == "pdf" else {"Description": caption}
            figure.savefig(path, dpi=self.dpi, facecolor="white", transparent=False,
                           bbox_inches=None, metadata=metadata)
            files.append(path)
        dimensions = tuple(figure.get_size_inches())
        plt.close(figure)
        self.figures.append({"id": name, "caption": str(cap.relative_to(self.directory)),
            "alt_text": alt, "width_inches": dimensions[0], "height_inches": dimensions[1],
            "raster_dpi": self.dpi, "background": "opaque white",
            "files": {str(path.relative_to(self.directory)): {"sha256": digest(path), "bytes": path.stat().st_size} for path in files},
            "source_inputs": dict(self.evidence.files), "visual_inspection": "pending manual review"})
        if len(self.figures)%10 == 0 or name in ("F2_primary_variance_ratio", "F7_oracle_error_sources"):
            print(f"Exported {len(self.figures)} figures; latest {name}", flush=True)


def historical_bound_audit(rows):
    """All 42 historical IID-positive rows, including every failure/violation."""
    out = []
    for row in rows:
        if row.get("generator") != "GEN-IID" or not finite(row.get("b")) > 0:
            continue
        n, _, b = scenario_key(row)
        bound = n/(3*b*(1-b/math.comb(n-1, 2)))
        information = finite(row.get("information"))
        out.append(dict(row, complete_bound=bound,
            information_to_complete_bound=information/bound if math.isfinite(information) else None,
            exceeds_complete_bound=(information > bound*(1+1e-10)) if math.isfinite(information) else None,
            historical_graphs_are_reused=True, covariance_is_twenty_graph_plugin=True,
            information_was_not_clipped=True))
    return out


def choose_run(evidence, experiment, explicit=None):
    if explicit:
        directory = Path(explicit)
        if not directory.is_absolute():
            directory = evidence.root/directory
    else:
        registry = evidence.json(evidence.root/"reports/stage4/s1/results_manifest.json")
        matching = [row for row in registry["experiments"] if row["experiment"] == experiment and row["status"] == "completed"]
        if len(matching) != 1:
            raise ValueError(f"Specify an explicit {experiment} run; completed matches={len(matching)}")
        directory = evidence.root/matching[0]["run_id"]
    manifest = evidence.json(directory/"run_manifest.json")
    if manifest["experiment"] != experiment or manifest["status"] != "completed":
        raise ValueError("Only a completed matching frozen run can be analyzed")
    index = evidence.json(directory/"artifact_index.json")
    if digest(directory/"artifact_index.json") != manifest["artifact_index_sha256"]:
        raise ValueError("Run artifact index digest disagrees with closed manifest")
    return directory, manifest, index


def verify_read_inputs(evidence, directory, index):
    """Check every consumed run artifact against its closed artifact index."""
    for name, recorded in evidence.files.items():
        path = Path(name)
        path = path if path.is_absolute() else evidence.root/path
        if not path.is_relative_to(directory):
            continue
        relative = str(path.relative_to(directory))
        if relative in ("run_manifest.json", "artifact_index.json"):
            continue
        if relative not in index or recorded["sha256"] != index[relative]:
            raise ValueError(f"Consumed artifact disagrees with closed run index: {relative}")


def read_calibration(evidence, directory, index):
    plan = evidence.json(directory/"core_plan.json")
    references = evidence.json(directory/"population_references.json")
    rows, spectral = [], []
    for sid, item in plan.items():
        for entry in item["calibration"]:
            result_path = directory/entry["weights"]
            if entry.get("weights_sha256") and digest(result_path) != entry["weights_sha256"]:
                raise ValueError("Saved calibration result changed")
            result = evidence.json(result_path)
            audit_path = result_path.parent/"calibration_audit.json.gz"
            audit = evidence.json(audit_path)
            for saved in result["rows"]:
                row = dict(saved, scenario_id=sid, source_result=str(result_path.relative_to(evidence.root)),
                           source_audit=str(audit_path.relative_to(evidence.root)))
                R = str(integer(row["calibration_R"]))
                label = f"{row['covariance_method']}|{row['moment_set']}"
                interval = audit.get("bootstrap", {}).get(R, {}).get("intervals", {}).get(label, {}).get("information", {})
                row.update(bootstrap_information_low=interval.get("low"), bootstrap_information_high=interval.get("high"),
                    bootstrap_defined=interval.get("defined"), bootstrap_undefined=interval.get("undefined"))
                rows.append(row)
                full = audit["audits"][saved["id"]]
                for kind, values in (("covariance", full["raw_spectral"]["eigenvalues"]),
                                     ("bound_gap", (full.get("psd_gap") or {}).get("eigenvalues", []))):
                    for j, value in enumerate(values):
                        spectral.append({"scenario_id": sid, "n": saved["n"], "tau": saved["tau"], "b": saved["b"],
                            "calibration_R": saved["calibration_R"], "batch": saved.get("batch", 0),
                            "moment_set": saved["moment_set"], "covariance_method": saved["covariance_method"],
                            "spectrum_kind": kind, "eigen_index": j, "eigenvalue": value,
                            "covariance_rank": saved["covariance_rank"], "bound_status": saved["bound_status"]})
            for path in (result_path, audit_path):
                relative = str(path.relative_to(directory))
                if relative in index and digest(path) != index[relative]:
                    raise ValueError("Closed calibration artifact checksum changed")
    return rows, spectral, references


def main_rows(rows):
    return [row for row in rows if row.get("covariance_method") in METHODS and not truth(row.get("calibration_only_sensitivity", False))]


def panels(title, *, x_label, y_label):
    fig, axes = plt.subplots(5, 2, figsize=(12, 14), layout="constrained", sharex=True)
    fig.suptitle(title, fontsize=14)
    for ax, name in zip(axes.flat, SETS):
        ax.set_title(name)
        ax.set_xlabel(x_label); ax.set_ylabel(y_label)
        ax.grid(True, alpha=.15)
    return fig, list(axes.flat)


def legend(figure, axes):
    handles = [Line2D([], [], color=COLORS[m], marker=MARKERS[m], linestyle=LINES[m], label=m) for m in METHODS]
    axes[0].legend(handles=handles, loc="best")


def missing_note(ax, rows, field, *, mark_prefix=True):
    bad = [r for r in rows if not math.isfinite(finite(r.get(field)))]
    if bad:
        ax.text(.98, .03, f"NA: {len(bad)}/{len(rows)}", transform=ax.transAxes, ha="right", fontsize=7)
        for row in bad if mark_prefix else []:
            x = finite(row.get("calibration_R"))
            if math.isfinite(x):
                ax.plot(x, -.035, marker="x", color="#555555", markersize=4,
                        transform=ax.get_xaxis_transform(), clip_on=False)


def curves(ax, rows, field, *, intervals=False):
    for method in METHODS:
        selected = [r for r in rows if r["covariance_method"] == method]
        primary = sorted([r for r in selected if integer(r.get("batch")) == 0], key=lambda r: integer(r["calibration_R"]))
        xs = [finite(r["calibration_R"]) for r in primary]
        ys = [finite(r.get(field)) for r in primary]
        ax.plot(xs, ys, color=COLORS[method], marker=MARKERS[method], linestyle=LINES[method], markersize=4)
        if intervals:
            lows = [finite(r.get("bootstrap_information_low")) for r in primary]
            highs = [finite(r.get("bootstrap_information_high")) for r in primary]
            ax.fill_between(xs, lows, highs, color=COLORS[method], alpha=.12)
        for row in selected:
            if integer(row.get("batch")):
                ax.plot(finite(row["calibration_R"]), finite(row.get(field)), marker="x", linestyle="none",
                        color=COLORS[method], markersize=6)
    ax.set_xscale("log", base=10)
    ax.set_xticks([20, 50, 100, 200, 500], labels=["20", "50", "100", "200", "500"])
    missing_note(ax, rows, field)


def render_f1(exports, rows):
    groups = defaultdict(list)
    for row in main_rows(rows): groups[scenario_key(row)].append(row)
    for key, selected in sorted(groups.items()):
        fig, axes = panels(f"F1 Calibration information — {scenario_label(key)}", x_label="Calibration graphs R (log10)", y_label="Local moment information (symlog)")
        for ax, name in zip(axes, SETS):
            subset = [r for r in selected if r["moment_set"] == name]
            curves(ax, subset, "information", intervals=True)
            ax.set_yscale("symlog", linthresh=1e-4, base=10)
            if key[2] > 0:
                bound = key[0]/(3*key[2]*(1-key[2]/math.comb(key[0]-1, 2)))
                ax.axhline(bound, color="#555555", linestyle=":", linewidth=1)
        legend(fig, axes)
        caption = (f"Saved SIM-CAL Oracle local moment information, {scenario_label(key)}. Blue circles/solid: RAW; brown squares/dashed: CF-COV. "
            "R=20/50/100/200/500 are correlated prefixes of the same calibration sequence. Crosses are independent extra calibration batches at R=200. "
            "Bands, where saved, are descriptive 2.5%–97.5% whole-graph calibration bootstrap percentiles (200 resamples) for RE3 and EXT5-C10; "
            "they are not independent evaluation intervals. NA points remain gaps, with counts shown. The y axis is symlog, linear within ±1e-4; no information or ratio is clipped. "
            + ("Dotted line is the exact interior complete-latent information bound; finite-sample violations remain visible. " if key[2] else "There is no interior complete-data bound at b=0; CF aliases RAW at null. ")
            + "Covariances and information are estimates, not population truth. Each independent sampling unit is a whole graph; no deployed estimator is evaluated here.")
        exports.figure(fig, "F1_information_"+slug(key), selected, caption,
            "Ten panels show RAW and CF local information over calibration graph count, including saved uncertainty, extra batches, failures and the applicable interior bound.")


def render_f2(exports, holdout, primary):
    groups = defaultdict(list)
    for row in main_rows(holdout): groups[scenario_key(row)].append(row)
    for key, selected in sorted(groups.items()):
        fig, axes = panels(f"F2 Frozen-contrast variance — {scenario_label(key)}", x_label="Calibration working variance (symlog)", y_label="Independent evaluation variance (symlog)")
        for ax, name in zip(axes, SETS):
            subset = [r for r in selected if r["moment_set"] == name]
            coordinates = []
            for method in METHODS:
                batch0 = sorted([r for r in subset if r["covariance_method"] == method and integer(r.get("batch")) == 0], key=lambda r: integer(r["calibration_R"]))
                xs, ys = [finite(r.get("var_cal")) for r in batch0], [finite(r.get("var_eval")) for r in batch0]
                ax.plot(xs, ys, color=COLORS[method], marker=MARKERS[method], linestyle=LINES[method], markersize=4)
                for row in [r for r in subset if r["covariance_method"] == method]:
                    x, y = finite(row.get("var_cal")), finite(row.get("var_eval"))
                    if math.isfinite(x) and math.isfinite(y):
                        coordinates.extend([x, y])
                        lo, hi = finite(row.get("variance_ci_low")), finite(row.get("variance_ci_high"))
                        if math.isfinite(lo) and math.isfinite(hi):
                            ax.vlines(x, lo, hi, color=COLORS[method], linewidth=.8, alpha=.6)
                            coordinates.extend([lo, hi])
                        if integer(row.get("batch")):
                            ax.plot(x, y, "x", color=COLORS[method], markersize=6)
                        else:
                            ax.annotate(str(integer(row["calibration_R"])), (x, y), xytext=(3, 3), textcoords="offset points", fontsize=6)
            if coordinates:
                low, high = min(coordinates), max(coordinates)
                if low == high: low, high = 0., max(1., high*1.1)
                ax.plot([low, high], [low, high], ":", color="#555555", linewidth=1)
            ax.set_xscale("symlog", linthresh=1e-6, base=10)
            ax.set_yscale("symlog", linthresh=1e-6, base=10)
            missing_note(ax, subset, "var_eval", mark_prefix=False)
        legend(fig, axes)
        Rs = sorted({integer(row.get("evaluation_R")) for row in selected})
        caption = (f"Frozen contrasts, {scenario_label(key)}, independent evaluation graph counts {Rs}. Same calibration sequence supplies prefix weights; "
            "no evaluation graph selects weights. RAW/CF use color, marker and line style as in F1. Point labels are calibration R; crosses are extra independent training batches. "
            "Vertical segments are saved descriptive 95% whole-graph evaluation bootstrap intervals conditional on the frozen weights; no bootstrap refits weights. "
            "Dotted diagonal is agreement, not a fitted regression. Calibration x values are declared working-covariance variances; CF working and empirical training variances can differ. "
            "Both axes are symlog with a ±1e-6 linear region, preserving zeros and all finite anomalies. Missing estimates remain NA; prefixes and repeated evaluation use are correlated.")
        exports.figure(fig, "F2_variance_validation_"+slug(key), selected, caption,
            "Ten panels compare saved calibration predictions with independently measured frozen-contrast variances and saved uncertainty; the identity diagonal and all failures are retained.")
    if primary:
        fig, ax = plt.subplots(figsize=(9, max(3.6, .6*len(primary)+1.5)), layout="constrained")
        for i, row in enumerate(primary):
            value, lo, hi = (finite(row.get(k)) for k in ("variance_ratio", "ratio_ci_low", "ratio_ci_high"))
            if math.isfinite(lo) and math.isfinite(hi): ax.hlines(i, lo, hi, color="#0072B2", linewidth=2)
            if math.isfinite(value): ax.plot(value, i, "D", color="#0072B2")
            else: ax.text(.02, i, "NA", transform=ax.get_yaxis_transform())
        ax.axvline(1, linestyle="--", color="#555555", label="No variance improvement")
        ax.axvline(.8, linestyle=":", color="#555555", label="Prespecified 20% reduction screen")
        ax.set_yticks(range(len(primary)), [scenario_label(scenario_key(row)) for row in primary])
        values = [finite(row.get(key)) for row in primary for key in ("variance_ratio", "ratio_ci_low", "ratio_ci_high")]
        values = [value for value in values if math.isfinite(value)]
        positive = bool(values) and min(values)>0
        if positive:
            ax.set_xscale("log", base=10)
            ax.set_xlim(min(values+[.8,1.])/1.15, max(values+[.8,1.])*1.15)
        else:
            ax.set_xscale("symlog", linthresh=.1, base=10)
        ax.set_ylim(-.5, len(primary)-.5)
        ax.set_xlabel("EXT5-C10 / RE3 independent variance ratio\n97.5% paired CI; "+("log10 axis" if positive else "symlog axis"))
        ax.set_title("F2 Primary comparisons: RAW, R=500, batch 0")
        ax.legend(loc="best"); ax.grid(axis="x", alpha=.15)
        exports.figure(fig, "F2_primary_variance_ratio", primary,
            "Predeclared strong-heterogeneity positive comparisons from primary_comparisons.csv. Segments are the saved two-sided 97.5% paired whole-graph bootstrap intervals, "
            "conditional on RAW R=500 batch-0 calibration weights; they account for the two primary n scenarios as prespecified. No interval is recomputed or clipped. "
            "The ratio measures fixed local contrasts, not nonlinear GMM MAE or reconstruction. Missing or infinite endpoints remain explicitly undefined in the table.",
            "A forest plot shows the two prespecified variance ratios with paired confidence intervals, the no-improvement line and the 20 percent reduction screen.")


def render_f3(exports, rows, spectral):
    groups = defaultdict(list)
    for row in main_rows(rows): groups[scenario_key(row)].append(row)
    for key, selected in sorted(groups.items()):
        fig, axes = panels(f"F3 PSD bound-gap audit — {scenario_label(key)}", x_label="Calibration graphs R (log10)", y_label="Relative negative gap (symlog)")
        for ax, name in zip(axes, SETS):
            subset = [r for r in selected if r["moment_set"] == name]
            curves(ax, subset, "psd_gap_relative_negative")
            ax.set_yscale("symlog", linthresh=1e-12, base=10)
            ax.axhline(1e-10, color="#555555", linestyle=":", linewidth=1)
        legend(fig, axes)
        exports.figure(fig, "F3_psd_gap_"+slug(key), selected,
            f"All RAW/CF bound-gap diagnostics, {scenario_label(key)}. Relative negativity is max(0,-lambda_min(H_s))/||Sigma_s||2; "
            "the matrix is never PSD-projected or clipped. The dotted line is the declared 1e-10 relative roundoff tolerance. "
            "CF PSD is a construction property, not independent validation. Null uses the observed-U right-score upper bound, whereas interior b uses complete-latent information. "
            "Axes are symlog (y linear within ±1e-12); zero values, failures and extra batches remain visible.",
            "Ten panels show whether covariance estimates violate the relevant rank-one information bound over calibration size, preserving raw negative-eigenvalue evidence.")
        display = [r for r in spectral if scenario_key(r) == key and r["covariance_method"] in METHODS
                   and integer(r["batch"]) == 0 and integer(r["calibration_R"]) == 500]
        if not display: continue
        labels = [(name, method) for name in SETS for method in METHODS]
        matrices = []
        for kind in ("covariance", "bound_gap"):
            array = np.full((len(labels), 5), np.nan)
            for row in display:
                if row["spectrum_kind"] == kind:
                    array[labels.index((row["moment_set"], row["covariance_method"])), integer(row["eigen_index"])] = finite(row["eigenvalue"])
            matrices.append(array)
        all_values = np.concatenate([a[np.isfinite(a)] for a in matrices])
        extent = max(float(np.max(np.abs(all_values))) if len(all_values) else 0., 1e-12)
        norm = SymLogNorm(linthresh=1e-12, vmin=-extent, vmax=extent, base=10)
        cmap = matplotlib.colormaps["RdBu_r"].with_extremes(bad="#AAAAAA")
        fig, axes = plt.subplots(1, 2, figsize=(12, 8), layout="constrained", sharey=True)
        for ax, array, title in zip(axes, matrices, ("Scaled covariance spectrum", "Scaled information-bound gap spectrum")):
            artist = ax.imshow(np.ma.masked_invalid(array), aspect="auto", interpolation="nearest", cmap=cmap, norm=norm)
            ax.set_title(title); ax.set_xlabel("Ascending eigenvalue index")
            ax.set_xticks(range(5), [str(i+1) for i in range(5)])
            ax.set_yticks(range(len(labels)), [f"{name} | {method}" for name, method in labels])
        fig.colorbar(artist, ax=axes, label="Signed eigenvalue; symlog, linear within ±1e-12", shrink=.8)
        fig.suptitle(f"F3 Full spectra at R=500 — {scenario_label(key)}")
        exports.figure(fig, "F3_spectra_"+slug(key), display,
            f"Full saved eigenvalue spectra at R=500, batch 0, {scenario_label(key)}. Fixed moment scales are (7,70,5,1000,1,1,5,5,5), restricted to each statistic set. "
            "Left: Sigma_s; right: Sigma_s minus the applicable analytic rank-one bound term. A shared symmetric-log color normalization includes every finite value and its sign. "
            "Gray cells are absent dimensions or unavailable eigenvalues; three- and four-dimensional sets are not filled with invented zero eigenvalues. "
            "CF construction PSD does not independently validate covariance accuracy; rank failures and small eigenvalues remain in the full source table.",
            "Two signed-spectrum heatmaps retain all eigenvalues for RAW and CF across ten moment sets, with gray cells marking inapplicable dimensions.")


def read_boundary(evidence, directory):
    """Read actual boundary tables and saved risk intervals; do not resample."""
    tables = {name: evidence.csv(directory/name) for name in (
        "boundary_covariance.csv", "boundary_risk.csv", "boundary_mass.csv",
        "boundary_overlap.csv", "boundary_background_bias.csv")}
    config = evidence.json(directory/"config.json")
    risk_lookup = {}
    for row in tables["boundary_risk.csv"]:
        key = (integer(row["n"]), finite(row["b"]), finite(row["anchor_b"]), row["moment_set"])
        if key in risk_lookup: raise ValueError("Duplicate boundary risk row")
        risk_lookup[key] = row
    derivatives = {}
    for path in sorted((directory/"boundary").glob("*/point_*.json.gz")):
        record = evidence.json(path)
        scenario = record["provenance"]["scenario"]
        for anchor, result in record["risk"].items():
            for name, method in result["methods"].items():
                key = (integer(scenario["n"]), finite(scenario["b"]), finite(anchor), name)
                row = risk_lookup[key]
                interval = method.get("variance_bootstrap_interval", {})
                row.update(variance_ci_low=interval.get("low"), variance_ci_high=interval.get("high"),
                    variance_ci_confidence=interval.get("confidence"),
                    variance_ci_defined=interval.get("defined"), variance_ci_undefined=interval.get("undefined"),
                    source_point=str(path.relative_to(evidence.root)),
                    zero_event_mean=method.get("zero_event_distribution", {}).get("linear", {}).get("mean"),
                    positive_event_mean=method.get("positive_event_distribution", {}).get("linear", {}).get("mean"))
    for path in sorted((directory/"boundary").glob("*/right_derivative.json.gz")):
        n = int(path.parent.name)
        derivatives[n] = evidence.json(path) | {"stratum_R": config["stratum_R"],
            "source_point": str(path.relative_to(evidence.root))}
    return tables, derivatives


def sorted_lambda(rows):
    return sorted(rows, key=lambda row: finite(row["lambda3"]))


def lambda_axis(ax):
    ax.set_xscale("symlog", linthresh=.1, base=10)
    ax.set_xlim(left=0)
    for line in ax.lines:
        line.set_clip_on(False)  # retain the complete marker at lambda3=0
    ax.set_xlabel("Expected true triples lambda3 (symlog; zero explicit)")
    ax.grid(alpha=.15)


def saved_sem(ax, rows, value, sem, *, color, marker="o", linestyle="-", label=None):
    rows = sorted_lambda(rows)
    x, y = [finite(r["lambda3"]) for r in rows], [finite(r.get(value)) for r in rows]
    ax.plot(x, y, color=color, marker=marker, linestyle=linestyle, markersize=4, label=label)
    for row, xx, yy in zip(rows, x, y):
        se = finite(row.get(sem))
        if math.isfinite(yy) and math.isfinite(se):
            ax.vlines(xx, yy-se, yy+se, color=color, alpha=.6, linewidth=.8)


def render_f4(exports, covariance, derivatives):
    # C10/C20 summary values repeat over the ten information sets; select RE3
    # once for these raw-statistic panels, including rank-failed information.
    for n in sorted({integer(row["n"]) for row in covariance}):
        data = [r for r in covariance if integer(r["n"]) == n and r["moment_set"] == "RE3"]
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
        for i, statistic in enumerate(("C10", "C20")):
            for j, quantity in enumerate(("mean", "variance")):
                ax = axes[i, j]
                for source in STRAT_SOURCES:
                    if quantity == "mean" and source == "STRAT-CORRECTED": continue
                    subset = [row for row in data if row["source"] == source]
                    saved_sem(ax, subset, f"{statistic}_{quantity}", f"{statistic}_{quantity}_sem",
                        color=STRAT_COLORS[source], marker={"direct":"o", "STRAT-PLUGIN":"s", "STRAT-CORRECTED":"^"}[source],
                        linestyle=STRAT_LINES[source], label=source)
                if quantity == "mean":
                    direct = sorted_lambda([r for r in data if r["source"] == "direct"])
                    ax.plot([finite(r["lambda3"]) for r in direct], [finite(r[f"{statistic}_expected_mean"]) for r in direct],
                            color="#444444", linestyle="-.", label="Exact finite-model mean")
                lambda_axis(ax); ax.set_yscale("symlog", linthresh=1e-8, base=10)
                ax.set_ylabel(f"{statistic} {quantity} (symlog)"); ax.legend(fontsize=7)
        fig.suptitle(f"F4 Boundary moment changes — n={n}, tau=1.5")
        exports.figure(fig, f"F4_boundary_moments_n{n}", data,
            f"Saved C10/C20 means and variances, n={n}. Mean segments are ±1 saved graph/stratum SEM; variance segments are ±1 saved bootstrap SD of the covariance estimate, not confidence intervals. "
            "Direct means/variances use iid graphs. Stratified curves use independent fixed-count groups and b-specific tail groups; their fixed-k libraries are shared across b, so points are correlated. "
            "STRAT-PLUGIN and STRAT-CORRECTED share exactly the same mean, drawn once. Strata are used only for lambda3<=5; no missing higher-lambda strata are invented. "
            "The nine-dimensional statistic summaries repeat across information sets, so RE3 rows select each summary once without conditioning on successful information inversion. "
            "Both axes retain zero and signed uncertainty endpoints via symlog (x linear through ±.1, y through ±1e-8); no variance or uncertainty endpoint is clipped.",
            "Four panels compare direct and complete-stratified C10/C20 mean and variance changes with saved standard errors and the exact finite means.")
    for n, record in sorted(derivatives.items()):
        jb, analytic, se = (np.asarray(record[key], float) for key in ("jb", "analytic_jb0", "jb_sem"))
        plugin, corrected = np.asarray(record["plugin"], float), np.asarray(record["corrected"], float)
        bootstrap_sem = np.asarray(record["bootstrap"]["sem"], float)
        data = [{"n": n, "moment": MOMENT_LABELS[i], "scale": SCALES[i], "jb": jb[i], "analytic_jb0": analytic[i],
            "jb_sem": se[i], "covariance_derivative_plugin_diagonal": plugin[i, i],
            "covariance_derivative_corrected_diagonal": corrected[i, i], "derivative_bootstrap_sem": bootstrap_sem[i, i],
            "stratum_R": record["stratum_R"], "source_point": record["source_point"]} for i in range(9)]
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
        x = np.arange(9)
        axes[0].errorbar(x, jb/SCALES, yerr=se/SCALES, fmt="o", color="#0072B2", label="Independent k=0/1 means ±1 SEM")
        axes[0].plot(x, analytic/SCALES, "x", color="#B34700", label="Analytic b right derivative")
        axes[1].plot(x, np.diag(plugin)/SCALES**2, "s--", color="#B34700", label="Mean-difference plug-in")
        axes[1].errorbar(x, np.diag(corrected)/SCALES**2, yerr=np.diag(bootstrap_sem)/SCALES**2,
                         fmt="o-", color="#0072B2", label="Unbiased correction ±1 bootstrap SD")
        for ax in axes:
            ax.set_xticks(x, MOMENT_LABELS, rotation=40); ax.axhline(0, color="#555555", linewidth=.7)
            ax.set_yscale("symlog", linthresh=1e-6, base=10); ax.legend(fontsize=7); ax.grid(alpha=.15)
        axes[0].set_ylabel("Scaled j_b(0)")
        axes[1].set_ylabel("Scaled covariance right-derivative diagonal")
        fig.suptitle(f"F4 Null right derivatives — n={n}")
        exports.figure(fig, f"F4_right_derivatives_n{n}", data,
            f"Independent k=0/1 strata with R={record['stratum_R']} graphs per layer, n={n}. Left: c*(mean1-mean0), its independent-layer SEM, and analytic j_b(0). "
            "Right: the covariance derivative diagonal before/after subtracting c*(Vhat1/R1+Vhat0/R0) mean-noise bias; intervals are one saved stratified bootstrap SD, not exact confidence intervals. "
            "Signed covariance derivatives need not be PSD and negative directions are retained. Scales are the declared nine moment scales; y symlog is linear within ±1e-6. "
            "These are boundary derivatives, not evidence that every variance increases or that the first-order approximation is valid at fixed positive b as n grows.",
            "Two panels compare independent-stratum and analytic null mean derivatives, and show plug-in versus unbiased covariance-derivative diagonals without removing negative directions.")


def render_f5(exports, covariance, risk, overlap):
    for n in sorted({integer(row["n"]) for row in covariance}):
        selected = [row for row in covariance if integer(row["n"]) == n and row["moment_set"] in BOUNDARY_SETS]
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
        null = [row for row in selected if finite(row["b"]) == 0]
        for i, name in enumerate(BOUNDARY_SETS):
            for j, source in enumerate(STRAT_SOURCES):
                row = next((r for r in null if r["moment_set"] == name and r["source"] == source), None)
                value = finite(row.get("information")) if row else math.nan
                if math.isfinite(value): axes[0].plot(i+(j-1)*.17, value, marker=("o", "s", "^")[j], color=STRAT_COLORS[source], linestyle="none", label=source if i == 0 else None)
                else: axes[0].text(i+(j-1)*.17, .01, "NA", fontsize=6, rotation=90, transform=axes[0].get_xaxis_transform())
        bounds = [finite(r.get("bound")) for r in null]
        bound = next((v for v in bounds if math.isfinite(v)), None)
        if bound is not None: axes[0].axhline(bound, color="#555555", linestyle=":", label="Observed-U null score upper")
        elif null:
            axes[0].text(.02, .95, f"Upper log bound={null[0].get('log_bound')}", transform=axes[0].transAxes, va="top")
        axes[0].set_xticks(range(4), BOUNDARY_SETS, rotation=25)
        axes[0].set_title("Null b=0: separate one-sided bound")
        axes[0].set_ylabel("Local moment information (symlog)")
        axes[0].set_yscale("symlog", linthresh=.01, base=10); axes[0].legend(fontsize=7)
        positive = [row for row in selected if finite(row["b"]) > 0]
        for name in BOUNDARY_SETS:
            for source in STRAT_SOURCES:
                subset = sorted_lambda([r for r in positive if r["moment_set"] == name and r["source"] == source])
                axes[1].plot([finite(r["lambda3"]) for r in subset], [finite(r.get("information")) for r in subset],
                    color=SET_COLORS[name], linestyle=STRAT_LINES[source], marker=SET_MARKERS[name], markersize=3,
                    label=name if source == "direct" else None)
        bound_rows = sorted_lambda([r for r in positive if r["moment_set"] == "RE3" and r["source"] == "direct"])
        axes[1].plot([finite(r["lambda3"]) for r in bound_rows], [finite(r.get("bound")) for r in bound_rows],
                     color="#222222", linestyle="-.", label="Interior complete-data bound")
        axes[1].set_xscale("log", base=10); axes[1].set_xlabel("Positive expected triples lambda3 (log10)")
        axes[1].set_yscale("symlog", linthresh=.01, base=10); axes[1].set_ylabel("Local moment information (symlog)")
        axes[1].set_title("Positive b: no line joined to the null")
        axes[1].legend(fontsize=7)
        for ax in axes: ax.grid(alpha=.15)
        fig.suptitle(f"F5 Boundary information and distinct bounds — n={n}, tau=1.5")
        exports.figure(fig, f"F5_information_bounds_n{n}", selected,
            f"Saved direct and complete-stratified local information, n={n}, tau=1.5. Null is isolated from positive b: the null upper is E_U I_0,U, whereas positive b uses n/(3bq). "
            "A giant null upper may be loose and is not graph-only information. Positive-panel colors/markers identify moment sets; solid/dashed/dotted lines indicate direct/stratified plug-in/corrected covariance. "
            "No null point is joined to positive b as a regular information limit. Rank failures remain NA; all information/bound anomalies remain in the table and axis extent. "
            "This is Oracle local linear information, not a single-graph confidence interval or actual nonlinear estimator risk.",
            "Separate null and positive panels show local information with the appropriate one-sided or complete-data upper bound, keeping all failures and large values.")
        rows = [row for row in risk if integer(row["n"]) == n]
        if rows:
            anchors = sorted({finite(row["anchor_b"]) for row in rows})
            fig, axes = plt.subplots(len(anchors), 2, figsize=(13, 4*len(anchors)), layout="constrained", squeeze=False)
            for i, anchor in enumerate(anchors):
                for name in BOUNDARY_SETS:
                    subset = sorted_lambda([row for row in rows if row["moment_set"] == name and finite(row["anchor_b"]) == anchor])
                    x = [finite(r["lambda3"]) for r in subset]
                    axes[i, 0].plot(x, [finite(r.get("var_eval")) for r in subset], color=SET_COLORS[name], marker=SET_MARKERS[name], markersize=3, label=name)
                    for row in subset:
                        lo, hi = finite(row.get("variance_ci_low")), finite(row.get("variance_ci_high"))
                        if math.isfinite(lo) and math.isfinite(hi): axes[i, 0].vlines(finite(row["lambda3"]), lo, hi, color=SET_COLORS[name], alpha=.5, linewidth=.8)
                    axes[i, 1].plot(x, [finite(r.get("mse")) for r in subset], color=SET_COLORS[name], marker=SET_MARKERS[name], markersize=3, label=name)
                    axes[i, 1].plot(x, [finite(r.get("clipped_mse")) for r in subset], color=SET_COLORS[name], linestyle="--")
                for j, quantity in enumerate(("Variance", "MSE; solid raw / dashed max(0,L)")):
                    lambda_axis(axes[i, j]); axes[i, j].set_yscale("symlog", linthresh=1e-6, base=10)
                    axes[i, j].set_ylabel(quantity+" (symlog)"); axes[i, j].set_title(f"Frozen anchor b0={anchor:g}")
                    axes[i, j].legend(fontsize=7)
            fig.suptitle(f"F5 Frozen local contrasts across the b neighborhood — n={n}")
            exports.figure(fig, f"F5_anchor_risk_n{n}", rows,
                f"Independent direct-graph risk for fixed RAW R=500 weights at anchors b0=0/1, n={n}. Colors/markers identify the four prespecified sets. "
                "Variance segments are saved 95% graph-bootstrap intervals conditional on the fixed anchor weights. MSE shows raw linear outputs (solid) and the public max(0,L) rule (dashed); no clipping uses true b. "
                "Weights and the centering population moment remain fixed at each anchor. Off-anchor weights need not have unit current target response; the applicable interior variance floor is Vc(b)*(w'j_b(b))², not automatically Vc(b). "
                "These are local linear contrast risks, not fitted nonlinear GMM errors. Reused core graphs are counted once; no extra independent networks are created by evaluating two anchors. Both axes are symlog and all finite risk values remain visible.",
                "Four panels show how variance and raw versus nonnegative-clipped MSE change away from two frozen anchors, retaining saved uncertainty and unavailable contrasts.")
        ov = [row for row in overlap if integer(row["n"]) == n]
        if ov:
            fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
            base = sorted_lambda([r for r in ov if r["moment_set"] == "RE3"])
            axes[0].plot([finite(r["lambda3"]) for r in base], [finite(r["power_upper"]) for r in base], "o-", color="#444444")
            axes[0].axhline(.05, color="#666666", linestyle=":")
            axes[0].set_ylabel("Theoretical level-.05 power upper")
            for name in BOUNDARY_SETS:
                subset = sorted_lambda([r for r in ov if r["moment_set"] == name])
                for ax, field in zip(axes[1:], ("KS_distance", "histogram_overlap")):
                    ax.plot([finite(r["lambda3"]) for r in subset], [finite(r[field]) for r in subset],
                        color=SET_COLORS[name], marker=SET_MARKERS[name], markersize=3, label=name)
            for ax, label in zip(axes, ("Rare-event ceiling, not measured power", "Descriptive two-sample KS distance", "Descriptive fixed-bin overlap")):
                lambda_axis(ax); ax.set_title(label)
            axes[1].set_ylabel("KS distance"); axes[2].set_ylabel("Sum of binwise minimum masses")
            axes[2].legend(fontsize=7); fig.suptitle(f"F5 Rare events and distribution overlap — n={n}")
            exports.figure(fig, f"F5_overlap_limits_n{n}", ov,
                "Left: the exact mixture ceiling 1-.95*(1-b/K_n)^M3 for any level-.05 test under the same background; it is not a measured test power. "
                "Middle/right: saved descriptive KS distance and histogram overlap for anchor-0 frozen outputs versus their null outputs. Histogram bins have 101 fixed interior edges from -2 to 3 and two unbounded terminal bins; all outputs are retained. "
                "These empirical overlap quantities depend on finite samples and bins, are not exact total variation, and are not COND-T/EXT power. No hypothesis test is run by this analysis script.",
                "Three panels separate a theoretical rare-event power ceiling from descriptive null-to-positive KS distance and fixed-bin overlap of frozen contrast outputs.")


def render_f6(exports, mass, risk):
    for n in sorted({integer(row["n"]) for row in mass}):
        all_mass = [r for r in mass if integer(r["n"]) == n]
        ms = sorted({integer(r["m"]) for r in all_mass})
        if len(ms) != 4:
            raise ValueError("F6 expects all four frozen marking counts; adapt explicitly for a new design")
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
        for ax, m in zip(axes.flat, ms):
            subset = sorted_lambda([r for r in all_mass if integer(r["m"]) == m])
            for kind, color, marker in (("true", "#0072B2", "o"), ("false", "#B34700", "s")):
                saved_sem(ax, subset, "mean_"+kind, "sem_"+kind, color=color, marker=marker, label="Observed "+kind)
                ax.plot([finite(r["lambda3"]) for r in subset], [finite(r["expected_"+kind]) for r in subset],
                        color=color, linestyle="--", label="Finite-model "+kind)
            ax.set_title(f"m={m}"); lambda_axis(ax)
            ax.set_yscale("symlog", linthresh=1e-6, base=10); ax.set_ylabel("Weighted mass, 3/n normalization (symlog)")
            ax.legend(fontsize=7)
        fig.suptitle(f"F6 Signal and false mass: finite model vs direct graphs — n={n}")
        exports.figure(fig, f"F6_mass_model_n{n}", all_mass,
            f"Saved direct-graph mean true and false weighted triangle mass versus exact finite-model means, n={n}, tau=1.5. Vertical segments are ±1 whole-graph SEM, not confidence intervals. "
            "Each original direct graph remains present, including N3=0 graphs. Shared core-evaluation records and multiple m values are not new independent networks. "
            "At b=0 true mass is genuinely zero, but true-retention and false/true ratios are undefined and remain NA in the table. Masses use the 3/n normalization and are not discrete prediction precision.",
            "Four panels compare observed and finite-model true/false weighted mass at all fixed marking counts, retaining null zeros and graph-level standard errors.")
        primary_mass = sorted([r for r in all_mass if finite(r["b"]) == 1.], key=lambda r: integer(r["m"]))
        if not primary_mass: continue
        primary_risk = [r for r in risk if integer(r["n"]) == n and finite(r["b"]) == 1. and finite(r["anchor_b"]) == 1.]
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
        for xkey, ykey, style, label in (("true_retention", "false_true_ratio", "o-", "Pooled direct mass"),
                                        ("expected_true_retention", "expected_false_true_ratio", "s--", "Finite-model expectation")):
            axes[0].plot([finite(r.get(xkey)) for r in primary_mass], [finite(r.get(ykey)) for r in primary_mass], style, label=label)
        for row in primary_mass:
            x, y = finite(row.get("true_retention")), finite(row.get("false_true_ratio"))
            if math.isfinite(x) and math.isfinite(y): axes[0].annotate(f"m={integer(row['m'])}", (x, y), xytext=(-35, 5) if x>.9 else (3, 3), textcoords="offset points", fontsize=8)
        axes[0].set_xlabel("True weighted mass retained"); axes[0].set_ylabel("False / true weighted mass (symlog)")
        axes[0].set_yscale("symlog", linthresh=.01, base=10); axes[0].legend(fontsize=8)
        combined = []
        for row in primary_risk:
            name = row["moment_set"]
            if name not in BOUNDARY_SETS: continue
            m = 0 if name == "RE3" else int((.2 if name == "EXT5-C20" else .1)*(n-3)+.5)
            mass_row = next(r for r in primary_mass if integer(r["m"]) == m)
            x, y = finite(mass_row.get("true_retention")), finite(row.get("var_eval"))
            combined.append(dict(row, associated_C_m=m, associated_true_retention=mass_row.get("true_retention"),
                                 associated_false_true_ratio=mass_row.get("false_true_ratio")))
            if math.isfinite(x) and math.isfinite(y):
                axes[1].plot(x, y, SET_MARKERS[name], color=SET_COLORS[name], label=name)
                lo, hi = finite(row.get("variance_ci_low")), finite(row.get("variance_ci_high"))
                if math.isfinite(lo) and math.isfinite(hi): axes[1].vlines(x, lo, hi, color=SET_COLORS[name], linewidth=1.5)
                offset={"RE3":(-42,4),"EXT3-C10":(12,16),"EXT5-C10":(12,-18),"EXT5-C20":(12,4)}[name]
                axes[1].annotate(name, (x, y), xytext=offset, textcoords="offset points", fontsize=8,
                    arrowprops={"arrowstyle":"-","color":SET_COLORS[name],"lw":.6})
        axes[1].set_xlabel("True mass retained by the associated t / C_m statistic")
        axes[1].set_ylabel("Independent same-anchor contrast variance (symlog)")
        axes[1].set_yscale("symlog", linthresh=1e-6, base=10)
        missing = sum(not math.isfinite(finite(row.get("var_eval"))) for row in combined)
        if missing:
            axes[1].text(.98, .03, f"NA contrasts: {missing}/{len(combined)}", transform=axes[1].transAxes, ha="right", fontsize=8)
        for ax in axes: ax.grid(alpha=.15)
        fig.suptitle(f"F6 Mass retention and fixed-contrast variance — n={n}, tau=1.5, b=1")
        exports.figure(fig, f"F6_retention_variance_n{n}", [dict(row, table_role="mass") for row in primary_mass]+[dict(row, table_role="risk") for row in combined],
            "Left compares pooled weighted-mass ratios and true-mass retention with finite-model expectations, with all marking counts and no ratio clipping. These are mass ratios, not discrete precision. "
            "Right uses the prespecified b=1 anchor on b=1 independent evaluation graphs: points are RAW R=500 fixed local contrasts, with saved 95% whole-graph bootstrap variance intervals. "
            "RE3 associates with ordinary t (m=0); EXT3-C10/EXT5-C10 share the C10 retention coordinate; EXT5-C20 uses C20. These sets also differ in background moments and weights, so the plot does not isolate a causal effect of m. "
            "A high retained mass fraction or low false/true ratio does not itself guarantee lower variance, nonlinear estimation accuracy, AP or F1. The same evaluation graphs are reused across methods and marking counts.",
            "Two panels place weighted false/true suppression beside true-signal retention and independently measured fixed-contrast variance, without treating mass as prediction precision.")


def read_oracle(evidence, directory, scenario_index):
    """Preserve raw metric dictionaries; obtain true labels only from B case id."""
    summaries = evidence.json(directory/"oracle_risk_summary.json")
    fit_rows = evidence.csv(directory/"oracle_fit_summary.csv")
    joined = []
    for row in summaries:
        sid = row["id"]
        if sid not in scenario_index:
            raise ValueError("Oracle case id is absent from the frozen B plan")
        true = scenario_index[sid]
        analysis_row = {"case_id": sid, "mode": row["mode"], "n": true["n"], "tau": true["tau"],
            "b": true["b"], "alpha": true["alpha"], "a_n": true["a_n"],
            "scenario_label_source": "B/core_plan.json joined by case id",
            "planned_graphs": row.get("planned_graphs"), "fitted_graphs": row.get("fitted_graphs"),
            "nonconverged": row.get("nonconverged"), "decomposition_defined": row.get("decomposition_defined"),
            "squared_error_terms_defined_graphs": row.get("squared_error_terms_defined_graphs")}
        for metric in ("b", "tau", "alpha", "a_n"):
            for name, value in row[metric].items():
                analysis_row[f"{metric}_{name}"] = value
        for name, value in row["b_squared_error_mean_terms"].items(): analysis_row[name] = value
        for name, value in row["b_squared_error_term_mcse"].items(): analysis_row[name+"_mcse"] = value
        joined.append(analysis_row)
    if len(joined) != 32 or len({r["case_id"] for r in joined}) != 8:
        raise ValueError("F7 requires all 32 method summaries from eight frozen scenes")
    return joined, fit_rows


def render_f7(exports, rows):
    modes = ("O0", "O1", "O2", "O3")
    mode_colors = ("#444444", "#0072B2", "#B34700", "#166C47")
    terms = ("linear_squared", "curvature_squared", "fit_squared", "linear_curvature_cross", "linear_fit_cross", "curvature_fit_cross")
    term_colors = ("#0072B2", "#B34700", "#166C47", "#865A96", "#666666", "#A67544")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), layout="constrained")
    for col, n in enumerate((100, 300)):
        scenes = sorted({scenario_key(r) for r in rows if integer(r["n"]) == n}, key=lambda key: (key[1], key[2]))
        x = np.arange(len(scenes))
        for j, mode in enumerate(modes):
            selected = [next(r for r in rows if scenario_key(r) == scene and r["mode"] == mode) for scene in scenes]
            values = [finite(r.get("b_mae")) for r in selected]
            errors = [finite(r.get("b_mae_mcse")) for r in selected]
            axes[0, col].bar(x+(j-1.5)*.19, values, width=.18, color=mode_colors[j], label=mode,
                             yerr=errors, error_kw={"elinewidth":.8, "capsize":2})
        axes[0, col].set_ylabel("b MAE; ±1 empirical whole-graph MCSE")
        axes[0, col].set_title(f"n={n}: all O0–O3 fits retained")
        axes[0, col].axhline(0, color="#555555", linewidth=.7); axes[0, col].legend(ncol=4, fontsize=8)
        o0 = [next(r for r in rows if scenario_key(r) == scene and r["mode"] == "O0") for scene in scenes]
        for j, term in enumerate(terms):
            axes[1, col].bar(x+(j-2.5)*.13, [finite(r.get(term)) for r in o0], width=.12,
                color=term_colors[j], hatch="//" if "cross" in term else None, label=term.replace("_", " "))
        totals = [sum(finite(r.get(term)) for term in terms) for r in o0]
        axes[1, col].plot(x, totals, "D", color="black", markersize=5, label="Sum including signed cross terms")
        axes[1, col].axhline(0, color="#555555", linewidth=.8)
        axes[1, col].set_ylabel("O0 mean squared-error algebraic terms")
        axes[1, col].set_title("Linear / curvature / fit terms with signed cross terms")
        for ax in axes[:, col]:
            ax.set_xticks(x, [f"tau={scene[1]:g}\nb={scene[2]:g}" for scene in scenes]); ax.grid(axis="y", alpha=.15)
    axes[1, 0].legend(fontsize=7, ncol=2)
    fig.suptitle("F7 Historical RE3 and Oracle error mechanisms: 240 reused graphs / 960 fits")
    exports.figure(fig, "F7_oracle_error_sources", rows,
        "Eight predeclared heterogeneous scenes use the first 30 previously generated EVAL graphs each, with four O0–O3 fits per graph. No new independent graph is created by an Oracle fit. "
        "True tau/b labels come from B/core_plan.json by case id, because the original risk JSON reuses scalar scenario keys for metric dictionaries; originals are unmodified. "
        "Top: b MAE including all defined outputs and saved empirical whole-graph MCSE, with no selection for convergence. These are descriptive MCSE, not simultaneous confidence intervals. "
        "Bottom: O0 exact linear/curvature/fitting squared-error terms and all three signed cross terms on their common algebraically defined graph subset; black diamonds are their sum. "
        "Negative cross terms are retained. The components are not independent nonnegative variance contributions and must not be added without their cross terms. Both bar axes retain a zero baseline and every finite value. "
        "Fixing true nuisance parameters changes the constrained fit objective; Oracle fitted risks are not Bayes-optimal recovery limits, and this stage trained no new Stage4 nonlinear estimator.",
        "Four panels compare b MAE of O0 through O3 across eight correctly labelled scenes, then retain positive and negative algebraic error terms for the original O0 estimator.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--calibration-run", type=Path)
    parser.add_argument("--holdout-run", type=Path)
    parser.add_argument("--boundary-run", type=Path)
    parser.add_argument("--error-run", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--history-only", action="store_true")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args(argv)
    if args.dpi < 150: raise ValueError("General research export requires dpi>=150; no journal compliance is implied")
    evidence = Evidence(args.root)
    script = evidence.record(Path(__file__))
    historical = historical_bound_audit(evidence.csv(evidence.root/"reports/stage4/information_summary.csv"))
    calibration, spectral, holdout, primary = [], [], [], []
    runs, pending, run_summaries, scenario_index = {}, [], {}, {}
    if not args.history_only:
        B, bm, bi = choose_run(evidence, "s1b_covariance", args.calibration_run)
        C, cm, ci = choose_run(evidence, "s1c_holdout", args.holdout_run)
        if bm["source_sha256"] != cm["source_sha256"]:
            raise ValueError("Calibration and evaluation must use the same frozen source")
        calibration, spectral, references = read_calibration(evidence, B, bi)
        scenario_index = {sid: row["scenario"] for sid, row in evidence.json(B/"core_plan.json").items()}
        A, am, ai = choose_run(evidence, "s1a_validation")
        if am["source_sha256"] != bm["source_sha256"]: raise ValueError("S1a and S1b study source disagree")
        run_summaries["S1a"] = evidence.json(A/"summary.json")
        verify_read_inputs(evidence, A.resolve(), ai)
        runs["S1a"] = {"directory": str(A.relative_to(evidence.root)), "manifest": am}
        run_summaries["S1b"] = evidence.json(B/"summary.json")
        run_summaries["S1c"] = evidence.json(C/"summary.json")
        holdout = evidence.csv(C/"holdout_summary.csv")
        primary = evidence.csv(C/"primary_comparisons.csv")
        holdout_config = evidence.json(C/"config.json")
        if {scenario_key(row) for row in primary} != {(100, 1.5, 1.), (300, 1.5, 1.)}:
            raise ValueError("Dedicated primary CSV must retain both predeclared strong-positive scenes")
        for row in primary:
            row["selection_is_primary_from_frozen_design"] = True
            row["primary_selection_basis"] = "dedicated CSV + frozen RAW/R500/batch0 strong-positive design; not raw primary boolean"
        evidence.csv(C/"paired_variance_comparisons.csv")
        # Full saved method intervals/provenance, including nested undefined statuses.
        for path in sorted((C/"holdout").glob("*.json.gz")): evidence.json(path)
        for path in sorted((C/"primary").glob("*.json.gz")): evidence.json(path)
        verify_read_inputs(evidence, B.resolve(), bi)
        verify_read_inputs(evidence, C.resolve(), ci)
        for name, directory, manifest in (("S1b", B, bm), ("S1c", C, cm)):
            runs[name] = {"directory": str(directory.relative_to(evidence.root)), "manifest": manifest}
    boundary_tables, derivatives, oracle_rows, oracle_fits = {}, {}, [], []
    if args.boundary_run:
        D, dm, di = choose_run(evidence, "s1d_boundary", args.boundary_run)
        if runs and dm["source_sha256"] != runs["S1b"]["manifest"]["source_sha256"]:
            raise ValueError("Boundary and calibration source disagree")
        boundary_tables, derivatives = read_boundary(evidence, D)
        run_summaries["S1d"] = evidence.json(D/"summary.json")
        verify_read_inputs(evidence, D.resolve(), di)
        runs["S1d"] = {"directory": str(D.relative_to(evidence.root)), "manifest": dm}
    if args.error_run:
        if not scenario_index: raise ValueError("F7 requires the frozen B plan for true scene labels")
        E, em, ei = choose_run(evidence, "s1e_error_sources", args.error_run)
        if em["source_sha256"] != runs["S1b"]["manifest"]["source_sha256"]: raise ValueError("Oracle and calibration study source disagree")
        oracle_rows, oracle_fits = read_oracle(evidence, E, scenario_index)
        run_summaries["S1e"] = evidence.json(E/"summary.json")
        verify_read_inputs(evidence, E.resolve(), ei)
        runs["S1e"] = {"directory": str(E.relative_to(evidence.root)), "manifest": em}
    # Deterministic identity uses actual input bytes, source script and options.
    payload = {"inputs": evidence.files, "dpi": args.dpi, "history_only": args.history_only}
    key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
    directory = args.output or evidence.root/"reports/stage4/s1/analysis"/key
    if not directory.is_absolute(): directory = evidence.root/directory
    exports = Exports(directory, evidence, args.dpi)
    exports.csv("historical_S0_information_bound_audit.csv", historical)
    exports.csv("historical_S0_bound_violations.csv", [r for r in historical if r["exceeds_complete_bound"]])
    exports.csv("calibration_all_rows.csv", calibration)
    exports.csv("calibration_full_spectra.csv", spectral)
    exports.csv("holdout_all_rows.csv", holdout)
    exports.csv("primary_comparisons.csv", primary)
    for name, rows in boundary_tables.items(): exports.csv(name, rows)
    if oracle_rows:
        exports.csv("oracle_risk_summary_joined_true_scenes.csv", oracle_rows)
        exports.csv("oracle_fit_rows.csv", oracle_fits)
    with plt.rc_context(STYLE):
        render_f1(exports, calibration)
        render_f2(exports, holdout, primary)
        render_f3(exports, calibration, spectral)
        if boundary_tables:
            render_f4(exports, boundary_tables["boundary_covariance.csv"], derivatives)
            render_f5(exports, boundary_tables["boundary_covariance.csv"], boundary_tables["boundary_risk.csv"], boundary_tables["boundary_overlap.csv"])
            render_f6(exports, boundary_tables["boundary_mass.csv"], boundary_tables["boundary_risk.csv"])
        else:
            pending.append("F4–F6 not requested: no completed boundary run supplied")
        if oracle_rows: render_f7(exports, oracle_rows)
    shutil.copyfile(script, exports.directory/"analysis_source.py")
    exports.json("figure_manifest.json", {"figures": exports.figures, "publisher_requirements": "unspecified; general research figures",
        "skill": "scientific-visualization; Scientific Agent Skills, Kassis et al. (2026), https://doi.org/10.48550/arXiv.2609.00065",
        "bibliography": "metadata inherited from the verified Stage4 acknowledgement; no additional literature review"})
    summary = {"historical_iid_positive_rows": len(historical),
        "historical_rows_with_defined_information": sum(math.isfinite(finite(r.get("information"))) for r in historical),
        "historical_bound_violations": sum(bool(r["exceeds_complete_bound"]) for r in historical),
        "calibration_records": len(calibration), "holdout_records": len(holdout),
        "calibration_status_counts": dict(Counter(str(r.get("status")) for r in calibration)),
        "holdout_status_counts": dict(Counter(str(r.get("status")) for r in holdout)),
        "figures": len(exports.figures), "pending": pending, "new_performance_graphs_generated_by_analysis": 0,
        "saved_run_input_summaries": run_summaries,
        "weights_refitted": False, "intervals_recomputed": False, "ratios_clipped": False,
        "library_versions": {"python": sys.version, "numpy": np.__version__, "matplotlib": matplotlib.__version__},
        "input_files": evidence.files, "runs": runs, "analysis_key": key,
        "created_at": datetime.now(timezone.utc).isoformat()}
    exports.json("analysis_audit.json", summary)
    outputs = {str(p.relative_to(exports.directory)): {"sha256": digest(p), "bytes": p.stat().st_size}
               for p in sorted(exports.directory.rglob("*")) if p.is_file()}
    exports.json("output_manifest.json", {"files": outputs, "manifest_self_excluded": True})
    print(json.dumps({"output": str(exports.directory), "analysis_key": key, "figures": len(exports.figures),
                      "historical_violations": summary["historical_bound_violations"], "pending": pending}, ensure_ascii=False))
    return exports.directory


if __name__ == "__main__":
    main()
