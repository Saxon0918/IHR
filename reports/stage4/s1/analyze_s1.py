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
        fig, ax = plt.subplots(figsize=(9, max(3, .6*len(primary)+1.5)), layout="constrained")
        for i, row in enumerate(primary):
            value, lo, hi = (finite(row.get(k)) for k in ("variance_ratio", "ratio_ci_low", "ratio_ci_high"))
            if math.isfinite(lo) and math.isfinite(hi): ax.hlines(i, lo, hi, color="#0072B2", linewidth=2)
            if math.isfinite(value): ax.plot(value, i, "D", color="#0072B2")
            else: ax.text(.02, i, "NA", transform=ax.get_yaxis_transform())
        ax.axvline(1, linestyle="--", color="#555555", label="No variance improvement")
        ax.axvline(.8, linestyle=":", color="#555555", label="Prespecified 20% reduction screen")
        ax.set_yticks(range(len(primary)), [scenario_label(scenario_key(row)) for row in primary])
        ax.set_xscale("symlog", linthresh=.1, base=10)
        ax.set_xlabel("EXT5-C10 / RE3 independent variance ratio (symlog)")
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--calibration-run", type=Path)
    parser.add_argument("--holdout-run", type=Path)
    parser.add_argument("--boundary-run", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--history-only", action="store_true")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args(argv)
    if args.dpi < 150: raise ValueError("General research export requires dpi>=150; no journal compliance is implied")
    evidence = Evidence(args.root)
    script = evidence.record(Path(__file__))
    historical = historical_bound_audit(evidence.csv(evidence.root/"reports/stage4/information_summary.csv"))
    calibration, spectral, holdout, primary = [], [], [], []
    runs, pending, run_summaries = {}, [], {}
    if not args.history_only:
        B, bm, bi = choose_run(evidence, "s1b_covariance", args.calibration_run)
        C, cm, ci = choose_run(evidence, "s1c_holdout", args.holdout_run)
        if bm["source_sha256"] != cm["source_sha256"]:
            raise ValueError("Calibration and evaluation must use the same frozen source")
        calibration, spectral, references = read_calibration(evidence, B, bi)
        run_summaries["S1b"] = evidence.json(B/"summary.json")
        run_summaries["S1c"] = evidence.json(C/"summary.json")
        holdout = evidence.csv(C/"holdout_summary.csv")
        primary = evidence.csv(C/"primary_comparisons.csv")
        evidence.csv(C/"paired_variance_comparisons.csv")
        # Full saved method intervals/provenance, including nested undefined statuses.
        for path in sorted((C/"holdout").glob("*.json.gz")): evidence.json(path)
        for path in sorted((C/"primary").glob("*.json.gz")): evidence.json(path)
        verify_read_inputs(evidence, B.resolve(), bi)
        verify_read_inputs(evidence, C.resolve(), ci)
        for name, directory, manifest in (("S1b", B, bm), ("S1c", C, cm)):
            runs[name] = {"directory": str(directory.relative_to(evidence.root)), "manifest": manifest}
    boundary_tables = {}
    if args.boundary_run:
        D, dm, di = choose_run(evidence, "s1d_boundary", args.boundary_run)
        if runs and dm["source_sha256"] != runs["S1b"]["manifest"]["source_sha256"]:
            raise ValueError("Boundary and calibration source disagree")
        for name in ("boundary_covariance.csv", "boundary_risk.csv", "boundary_mass.csv"):
            boundary_tables[name] = evidence.csv(D/name)
        run_summaries["S1d"] = evidence.json(D/"summary.json")
        verify_read_inputs(evidence, D.resolve(), di)
        runs["S1d"] = {"directory": str(D.relative_to(evidence.root)), "manifest": dm}
        pending.append("F4–F6 rendering awaits the final boundary schema review; raw saved tables are preserved")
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
    with plt.rc_context(STYLE):
        render_f1(exports, calibration)
        render_f2(exports, holdout, primary)
        render_f3(exports, calibration, spectral)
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
