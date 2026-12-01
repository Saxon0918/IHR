"""Evidence-preserving, provisional research figures and their source tables.

Only phase-region diagrams are analytic design figures. Every observed-data
plot requires actual records. Missing observations remain gaps, and network
bootstrap intervals never resample individual candidates.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np


@contextmanager
def _style():
    import matplotlib as mpl
    with mpl.rc_context({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.2,
                         "figure.facecolor": "white", "savefig.facecolor": "white",
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"}):
        yield


def _frame(records):
    import pandas as pd
    if isinstance(records, (str, Path)):
        return pd.read_csv(records)
    if hasattr(records, "columns"):
        return records.copy()
    rows = []
    for item in records:
        row = {key: value for key, value in item.items() if key != "metrics"}
        metrics = item.get("metrics", {})
        for k, values in metrics.get("per_order", {}).items():
            for name, value in values.items():
                if isinstance(value, (int, float)) or value is None:
                    row[f"{name}_{k}"] = value
        for name, value in metrics.get("global", {}).items():
            if isinstance(value, (int, float)) or value is None:
                row[name] = value
        rows.append(row)
    return pd.DataFrame(rows)


def _export(fig, output, data, caption, parameters, *, overwrite=False):
    import matplotlib
    import pandas as pd
    import matplotlib.pyplot as plt
    output = Path(output)
    if output.suffix in {".png", ".pdf", ".svg"}:
        output = output.with_suffix("")
    output.parent.mkdir(parents=True, exist_ok=True)
    destinations = {suffix: output.with_suffix(suffix) for suffix in (".png", ".pdf", ".csv", ".manifest.json", ".caption.txt")}
    if not overwrite and any(path.exists() for path in destinations.values()):
        raise FileExistsError(f"Figure already exists: {output}; explicitly set overwrite=True to replace")
    frame = data if hasattr(data, "to_csv") else pd.DataFrame(data)
    frame.to_csv(destinations[".csv"], index=False)
    fig.savefig(destinations[".png"], dpi=300, facecolor="white")
    fig.savefig(destinations[".pdf"], facecolor="white")
    destinations[".caption.txt"].write_text(caption + "\n", encoding="utf-8")
    manifest = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "matplotlib_version": matplotlib.__version__, "parameters": parameters,
                "caption": caption, "destination": "provisional_general_research_figure",
                "publisher_requirements": "not_selected_or_verified",
                "size_inches": fig.get_size_inches().tolist(), "png_dpi": 300,
                "missing_data": "NA retained as gaps; never replaced with zero",
                "files": {suffix: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                          for suffix, path in destinations.items() if suffix != ".manifest.json"}}
    destinations[".manifest.json"].write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    plt.close(fig)
    return {suffix.lstrip("."): str(path) for suffix, path in destinations.items()}


def _mean_ci(values, rng, bootstrap):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if not len(a):
        return np.nan, np.nan, np.nan, 0
    if len(a) > 1 and bootstrap:
        samples = rng.choice(a, size=(bootstrap, len(a)), replace=True).mean(axis=1)
        low, high = np.quantile(samples, [0.025, 0.975])
    else:
        low = high = a[0]
    return float(np.mean(a)), float(low), float(high), len(a)


def plot_theory_vs_observed(records, output, *, x="n", observed="hidden2", theory="theory_hidden2",
                            group_by=("delta2", "delta3"), bootstrap=2000, seed=0, overwrite=False):
    """Plot independent-network mean/CI as points against theoretical lines."""
    import matplotlib.pyplot as plt
    frame = _frame(records)
    for name in (x, observed, theory):
        if name not in frame:
            raise ValueError(f"Missing data column: {name}")
    group_by = tuple(key for key in group_by if key in frame)
    rng = np.random.default_rng(seed)
    summaries = []
    keys = list(group_by) + [x]
    for condition, subset in frame.groupby(keys, dropna=False, sort=True):
        condition = condition if isinstance(condition, tuple) else (condition,)
        row = dict(zip(keys, condition))
        # Multiple algorithm seeds for one generated graph are one replicate.
        values = subset.groupby("instance_id")[observed].mean().to_numpy() if "instance_id" in subset else subset[observed].to_numpy()
        mean, low, high, count = _mean_ci(values, rng, bootstrap)
        theoretical = subset[theory].dropna().unique()
        if len(theoretical) > 1 and not np.allclose(theoretical, theoretical[0]):
            raise ValueError("Theory differs within plotting condition; include omitted parameters in group_by")
        row.update(observed_mean=mean, ci95_low=low, ci95_high=high, n_networks=count,
                   theory=float(theoretical[0]) if len(theoretical) else np.nan)
        summaries.append(row)
    summary = _frame(summaries)
    with _style():
        fig, ax = plt.subplots(figsize=(7.2, 4.8), layout="constrained")
        groups = summary.groupby(list(group_by), dropna=False, sort=True) if group_by else [((), summary)]
        colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#000000"]
        markers = ["o", "s", "^", "D", "v"]
        for i, (condition, subset) in enumerate(groups):
            subset = subset.sort_values(x)
            condition = condition if isinstance(condition, tuple) else (condition,)
            label = ", ".join(f"{name}={value}" for name, value in zip(group_by, condition)) or "all networks"
            color = colors[i % len(colors)]
            ax.plot(subset[x], subset["theory"], color=color, linestyle="--", label=f"{label}: theory")
            ax.errorbar(subset[x], subset["observed_mean"],
                        yerr=[subset["observed_mean"] - subset["ci95_low"], subset["ci95_high"] - subset["observed_mean"]],
                        fmt=markers[i % len(markers)], color=color, capsize=3, label=f"{label}: observed")
        ax.set(xlabel=x, ylabel=observed.replace("_", " "), title="Theory and independently generated networks")
        ax.legend(fontsize=8)
        return _export(fig, output, summary,
                       f"Dashed lines: finite-size theoretical expectation. Points: network means with 95% percentile "
                       f"bootstrap CI ({bootstrap} resamples, seed {seed}); n_networks is in the source table. "
                       "Multiple algorithm seeds within a graph are averaged first. Missing values remain gaps.",
                       {"x": x, "observed": observed, "theory": theory, "group_by": list(group_by),
                        "bootstrap": bootstrap, "seed": seed}, overwrite=overwrite)


def plot_phase_regions(output_dir, *, lower=-0.8, upper=0.8, points=81, overwrite=False):
    """Separate analytic exact/near-exact regions. These are not experimental results."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch
    if not -1 < lower < upper < 1 or points < 3:
        raise ValueError("Phase grid must lie inside (-1,1), with at least three points")
    delta = np.linspace(lower, upper, points)
    d2, d3 = np.meshgrid(delta, delta)
    maximum = np.maximum(d2, d3)
    exact = np.zeros_like(d2, dtype=int)
    exact[maximum < 0] = 1
    exact[d2 + d3 > 1e-12] = 2
    exact[np.isclose(d2 + d3, 0, atol=1e-12)] = 3
    near = (3 * maximum < 1 + d3).astype(int)
    colors = ["#DDDDDD", "#56B4E9", "#E69F00", "#CC79A7"]
    results = {}
    with _style():
        for name, values, labels in (
            ("exact", exact, ["Unknown region", "T5 sufficient", "T3 impossible", "T3 critical ceiling < 1"]),
            ("near_exact", near, ["No guarantee here", "T5 sufficient"]),
        ):
            fig, ax = plt.subplots(figsize=(6.4, 5.4), layout="constrained")
            cmap = ListedColormap(colors[:len(labels)])
            ax.pcolormesh(d2, d3, values, cmap=cmap, norm=BoundaryNorm(np.arange(len(labels) + 1) - 0.5, len(labels)), shading="nearest")
            if name == "exact":
                ax.plot(delta, -delta, color="black", linestyle="--", linewidth=1, label="delta2+delta3=0")
                ax.axvline(0, color="black", linestyle=":", linewidth=0.8)
                ax.axhline(0, color="black", linestyle=":", linewidth=0.8)
            else:
                ax.contour(d2, d3, 3 * maximum - 1 - d3, levels=[0], colors="black", linestyles="--")
            ax.set(xlabel=r"$\delta_2$", ylabel=r"$\delta_3$", xlim=(lower, upper), ylim=(lower, upper),
                   title=f"Analytic {name.replace('_', ' ')} regions (independent 2/3 model)")
            ax.legend(handles=[Patch(facecolor=colors[i], edgecolor="black", label=label) for i, label in enumerate(labels)],
                      loc="upper left", fontsize=8)
            table = [{"delta2": float(x), "delta3": float(y), "region_code": int(value), "region": labels[int(value)]}
                     for x, y, value in zip(d2.ravel(), d3.ravel(), values.ravel())]
            caption = ("Analytic research-design diagram, not measured algorithm performance. Independent Bernoulli "
                       "2/3-order model, fixed positive c2,c3 and -1<delta2,delta3<1. Exact: T5 suffices when "
                       "max(delta2,delta3)<0; T3 rules out success tending to one when delta2+delta3>=0, with critical "
                       "ceiling exp(-c2*c3/2). Near-exact: T5 suffices when 3*max(delta2,delta3)<1+delta3. "
                       "Unmarked regions have no asserted optimal threshold. Boundaries are computed numerically.")
            results[name] = _export(fig, Path(output_dir) / f"phase_{name}", table, caption,
                                    {"grid_lower": lower, "grid_upper": upper, "grid_points": points,
                                     "analytic_design_only": True}, overwrite=overwrite)
    return results


def plot_e3(records, output, *, x="sigma_u", metric="f1_3", method="method", bootstrap=2000,
            seed=0, overwrite=False):
    """Plot one declared E3 condition; unknown metadata must be filtered upstream."""
    import matplotlib.pyplot as plt
    frame = _frame(records)
    for name in (x, metric, method):
        if name not in frame:
            raise ValueError(f"Missing data column: {name}")
    if frame.empty:
        raise ValueError("No measured E3 rows were supplied")
    for condition in ("n", "d3", "mean_rho", "bar_rho", "rho_mean", "generator", "scenario"):
        if condition != x and condition in frame and frame[condition].nunique(dropna=False) > 1:
            raise ValueError(f"E3 plot mixes {condition} conditions; filter one comparable condition first")
    rng = np.random.default_rng(seed)
    rows = []
    for (label, value), subset in frame.groupby([method, x], dropna=False, sort=True):
        values = subset.groupby("instance_id")[metric].mean().to_numpy() if "instance_id" in subset else subset[metric].to_numpy()
        mean, low, high, count = _mean_ci(values, rng, bootstrap)
        rows.append({method: label, x: value, "mean": mean, "ci95_low": low, "ci95_high": high, "n_networks": count})
    summary = _frame(rows)
    with _style():
        fig, ax = plt.subplots(figsize=(7.2, 4.8), layout="constrained")
        colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#000000", "#E69F00"]
        for i, (label, subset) in enumerate(summary.groupby(method, sort=True)):
            subset = subset.sort_values(x)
            ax.errorbar(subset[x], subset["mean"],
                        yerr=[subset["mean"] - subset["ci95_low"], subset["ci95_high"] - subset["mean"]],
                        color=colors[i % len(colors)], marker=["o", "s", "^", "D", "v", "x"][i % 6],
                        linestyle=["-", "--", ":"][i % 3], capsize=3, label=str(label))
        ax.set(xlabel=x.replace("_", " "), ylabel=metric.replace("_", " "), title="Heterogeneous-background comparison")
        ax.legend(fontsize=8)
        return _export(fig, output, summary,
                       f"Network means and 95% network percentile bootstrap CI ({bootstrap} resamples, seed {seed}). "
                       "Oracle and estimated methods must be identified by their labels; the plot is a diagnostic comparison. "
                       "Undefined metrics remain missing. Each row gives the number of independent networks.",
                       {"x": x, "metric": metric, "method": method, "bootstrap": bootstrap, "seed": seed}, overwrite=overwrite)


def plot_calibration(result, output, *, label="posterior", overwrite=False):
    import matplotlib.pyplot as plt
    rows = result.get("bins", [])
    with _style():
        fig, (ax, counts) = plt.subplots(2, 1, figsize=(6.4, 6.0), layout="constrained", gridspec_kw={"height_ratios": [3, 1]})
        ax.plot([0, 1], [0, 1], color="black", linestyle="--", label="ideal calibration")
        ax.plot([r["mean_probability"] for r in rows], [r["observed_frequency"] for r in rows],
                marker="o", color="#0072B2", label=label)
        ax.set(xlabel="Mean posterior probability", ylabel="Observed positive frequency", xlim=(0, 1), ylim=(0, 1))
        ax.legend(fontsize=9)
        counts.bar(np.arange(len(rows)), [r["count"] for r in rows], color="#0072B2", edgecolor="black")
        counts.set(xlabel="Equal-mass bin index", ylabel="Bin count", ylim=(0, None))
        return _export(fig, output, rows,
                       "Descriptive reliability diagram and bin masses. Bins have equal mass; probability ties are split "
                       "proportionally. Candidates within a network are dependent, so candidate-bin confidence intervals "
                       "are not presented. Full versus feasible universe must be stated in the accompanying run metadata.",
                       {"label": label, "ece": result.get("ece"), "tie_policy": result.get("tie_policy")}, overwrite=overwrite)


def plot_risk_coverage(result, output, *, label="posterior", overwrite=False):
    import matplotlib.pyplot as plt
    rows = result.get("curve", [])
    positives = result.get("positive_prediction_curve", [])
    with _style():
        fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.2), layout="constrained")
        axes[0].plot([r["coverage"] for r in rows], [r["risk"] for r in rows], marker=".", color="#0072B2")
        axes[0].set(xlabel="Retained candidate fraction", ylabel="0/1 error rate", xlim=(0, 1), ylim=(0, 1), title=label)
        axes[1].plot([r["retained_true_recall"] for r in positives], [r["precision"] for r in positives],
                     marker="s", color="#D55E00")
        axes[1].set(xlabel="Retained true recall", ylabel="Positive prediction precision", xlim=(0, 1), ylim=(0, 1))
        table = [{"curve_type": "risk_coverage", **row} for row in rows] + [
            {"curve_type": "positive_predictions", **row} for row in positives]
        return _export(fig, output, table,
                       "Selective prediction at threshold 0.5. Left: confidence-ranked retained candidates versus error rate. "
                       "Right: precision among retained positive predictions versus retained true recall. Whole confidence ties "
                       "are retained together; plotted points are actual retention boundaries, not interpolated observations.",
                       {"label": label, "confidence_tie_policy": result.get("confidence_tie_policy")}, overwrite=overwrite)


def plot_empirical_phase_maps(records, output_dir, *, bootstrap=2000, seed=0,
                              group_by=("n", "method", "decision", "information_regime"),
                              grid_delta2=None, grid_delta3=None, overwrite=False):
    """Finite-n exact rates and ratio-of-sums risks on the actually run grid.

    Failed or absent cells remain NA. Method seeds are averaged within an
    independent network first. Source tables retain usable/recorded network
    and run counts and network-level confidence intervals. No interpolation,
    threshold inference, or smoothing is used.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Patch
    from .evaluation import wilson_interval
    frame = _frame(records)
    required = {"n", "method", "decision", "instance_id", "delta2", "delta3"}
    if frame.empty or not required.issubset(frame.columns):
        raise ValueError("Empirical phase maps need measured run rows with " + ", ".join(sorted(required)))
    if bootstrap < 0:
        raise ValueError("bootstrap must be nonnegative")
    if "exact" not in frame:
        frame["exact"] = np.nan  # An all-failed run still has a displayable NA grid.
    group_by = tuple(key for key in group_by if key in frame)
    # c2/c3 sensitivities must not be pooled into one density-exponent phase map.
    group_by += tuple(key for key in ("c2", "c3") if key in frame and key not in group_by)
    rng = np.random.default_rng(seed)
    fatal = {"failed", "error", "timeout", "unavailable", "skipped", "oom_risk", "truncated", "generation_failed"}
    groups = []
    for identity, subset in frame.groupby(list(group_by), dropna=False, sort=True):
        identity = identity if isinstance(identity, tuple) else (identity,)
        labels = dict(zip(group_by, identity))
        # All recorded grid coordinates, including only-failed coordinates,
        # define this experiment's grid. Missing method cells remain grey.
        same_condition = frame
        for key in ("n", "c2", "c3"):
            if key in labels:
                same_condition = same_condition[same_condition[key] == labels[key]]
        xs = np.sort(np.unique(np.asarray(grid_delta2, dtype=float))) if grid_delta2 is not None else np.sort(same_condition["delta2"].dropna().unique().astype(float))
        ys = np.sort(np.unique(np.asarray(grid_delta3, dtype=float))) if grid_delta3 is not None else np.sort(same_condition["delta3"].dropna().unique().astype(float))
        if not np.isfinite(xs).all() or not np.isfinite(ys).all():
            raise ValueError("Empirical phase-grid coordinates must be finite")
        table = []
        for y in ys:
            for x in xs:
                cell = subset[np.isclose(subset["delta2"], x) & np.isclose(subset["delta3"], y)]
                usable = cell[~cell.get("status", np.repeat("ok", len(cell))).isin(fatal)] if "status" in cell else cell
                columns = [key for key in ("exact", "fp_2", "fn_2", "true_count_2", "fp_3", "fn_3", "true_count_3") if key in usable]
                by_network = usable.groupby("instance_id")[columns].mean() if len(usable) else None
                for order in (2, 3):
                    truth_count = f"true_count_{order}"
                    if truth_count in usable:
                        repeated_counts = usable.groupby("instance_id")[truth_count].nunique(dropna=True)
                        if (repeated_counts > 1).any():
                            raise ValueError("The same network identity has inconsistent truth counts across method seeds")
                row = {**labels, "delta2": float(x), "delta3": float(y), "recorded_runs": len(cell),
                       "usable_runs": len(usable), "recorded_networks": int(cell["instance_id"].nunique()),
                       "usable_networks": int(len(by_network)) if by_network is not None else 0,
                       "cell_status": "not_computed" if cell.empty else "failed" if usable.empty else "observed",
                       "joint_exact_rate": np.nan, "joint_exact_ci95_low": np.nan, "joint_exact_ci95_high": np.nan,
                       "joint_exact_ci_method": "not_available"}
                if by_network is not None and "exact" in by_network:
                    exact_values = by_network["exact"].dropna().to_numpy()
                    if len(exact_values):
                        row["joint_exact_rate"] = float(np.mean(exact_values))
                        if np.isin(exact_values, [0, 1]).all():
                            low, high = wilson_interval(float(exact_values.sum()), len(exact_values))
                            ci_method = "wilson_independent_network_bernoulli"
                        else:
                            _, low, high, _ = _mean_ci(exact_values, rng, bootstrap)
                            ci_method = "network_bootstrap_after_within_network_seed_average"
                        row.update(joint_exact_ci95_low=low, joint_exact_ci95_high=high,
                                   joint_exact_ci_method=ci_method)
                for order in (2, 3):
                    risk_key = f"normalized_risk_{order}"
                    row.update({risk_key: np.nan, risk_key + "_ci95_low": np.nan,
                                risk_key + "_ci95_high": np.nan, f"sum_errors_{order}": np.nan,
                                f"sum_true_{order}": np.nan})
                    names = [f"fp_{order}", f"fn_{order}", f"true_count_{order}"]
                    if by_network is None or not all(key in by_network for key in names):
                        continue
                    usable_counts = by_network[names].dropna()
                    errors = usable_counts[names[0]].to_numpy() + usable_counts[names[1]].to_numpy()
                    counts = usable_counts[names[2]].to_numpy()
                    row[f"sum_errors_{order}"] = float(errors.sum())
                    row[f"sum_true_{order}"] = float(counts.sum())
                    if counts.sum() <= 0:
                        continue
                    row[risk_key] = float(errors.sum() / counts.sum())
                    if len(counts) == 1:
                        row[risk_key + "_ci95_low"] = row[risk_key + "_ci95_high"] = row[risk_key]
                    elif bootstrap:
                        indices = rng.integers(0, len(counts), (bootstrap, len(counts)))
                        denominator = counts[indices].sum(axis=1)
                        valid = denominator > 0
                        if valid.any():
                            low, high = np.quantile(errors[indices].sum(axis=1)[valid] / denominator[valid], [.025, .975])
                            row[risk_key + "_ci95_low"], row[risk_key + "_ci95_high"] = float(low), float(high)
                table.append(row)
        groups.append((labels, xs, ys, _frame(table)))
    results = []
    with _style():
        for labels, xs, ys, table in groups:
            if not len(xs) or not len(ys):
                continue
            metric_names = ("joint_exact_rate", "normalized_risk_2", "normalized_risk_3")
            fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), layout="constrained")
            def edges(values):
                if len(values) == 1:
                    return np.asarray([values[0] - .05, values[0] + .05])
                midpoints = (values[:-1] + values[1:]) / 2
                return np.r_[values[0] - (midpoints[0] - values[0]), midpoints,
                             values[-1] + (values[-1] - midpoints[-1])]
            x_edges, y_edges = edges(xs), edges(ys)
            for ax, metric in zip(axes, metric_names):
                grid = table.pivot(index="delta3", columns="delta2", values=metric).reindex(index=ys, columns=xs).to_numpy()
                # Common risk color scale across all method maps in this call.
                all_values = np.concatenate([t[metric].dropna().to_numpy() for _, _, _, t in groups])
                vmax = 1.0 if metric == "joint_exact_rate" else max(1.0, float(np.max(all_values)) if len(all_values) else 1.0)
                cmap = plt.get_cmap("viridis").with_extremes(bad="#C8C8C8")
                im = ax.pcolormesh(x_edges, y_edges, np.ma.masked_invalid(grid), cmap=cmap,
                                   vmin=0, vmax=vmax, shading="flat")
                for yi, y in enumerate(ys):
                    for xi, x in enumerate(xs):
                        if not np.isfinite(grid[yi, xi]):
                            ax.add_patch(Rectangle((x_edges[xi], y_edges[yi]), x_edges[xi + 1] - x_edges[xi],
                                                   y_edges[yi + 1] - y_edges[yi], facecolor="none", edgecolor="#666666", hatch="//", linewidth=.25))
                        if len(xs) * len(ys) <= 49:
                            text = "NA" if not np.isfinite(grid[yi, xi]) else f"{grid[yi, xi]:.2g}"
                            ax.text(x, y, text, ha="center", va="center", fontsize=8,
                                    color="white" if np.isfinite(grid[yi, xi]) and grid[yi, xi] < .5 * vmax else "black")
                ax.set(xlabel=r"$\delta_2$", ylabel=r"$\delta_3$", title=metric.replace("_", " "))
                if len(xs) <= 9:
                    ax.set_xticks(xs)
                if len(ys) <= 9:
                    ax.set_yticks(ys)
                fig.colorbar(im, ax=ax, label="Observed proportion" if metric == "joint_exact_rate" else "Sum errors / sum true edges")
            label = ", ".join(f"{key}={value}" for key, value in labels.items())
            fig.suptitle("Finite-n empirical recovery grid: " + label, fontsize=10)
            axes[0].legend(handles=[Patch(facecolor="#C8C8C8", hatch="//", edgecolor="#666666", label="NA: missing, failed, or zero denominator")],
                           loc="lower left", fontsize=7)
            slug = "__".join(f"{key}-{value}" for key, value in labels.items())
            slug = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in slug)
            caption = ("Finite-n empirical parameter-grid measurements, distinct from analytic phase-region diagrams. "
                       "Each colored cell is an actually evaluated grid point; there is no smoothing or interpolation. "
                       "Hatched grey cells are NA (missing/failed runs or undefined denominators), never zero-imputed. "
                       "Joint exact success is averaged across independent networks after within-network algorithm-seed averaging. "
                       "Normalized risks use sum(FP+FN)/sum(true edges), not mean per-network ratios. "
                       f"Source CSV retains recorded/usable run and network counts, Wilson exact CIs where binomial, and "
                       f"network-bootstrap risk CIs ({bootstrap} resamples, seed {seed}). A single-network risk interval is only "
                       "the observed point and carries no population-uncertainty claim. Failed executions must additionally be "
                       "reported in method execution-rate tables.")
            files = _export(fig, Path(output_dir) / ("empirical_phase__" + slug), table, caption,
                            {"group": {key: value.item() if hasattr(value, "item") else value for key, value in labels.items()},
                             "analytic_design_only": False, "interpolation": "none", "bootstrap": bootstrap, "seed": seed,
                             "statistical_unit": "independent_network"}, overwrite=overwrite)
            results.append({"group": labels, "files": files})
    return results


def plot_experiment_csv(path, output_dir, *, experiment="e1", overwrite=False):
    """Convenience interface for flat runner CSVs; skips absent column families."""
    frame = _frame(path)
    output_dir = Path(output_dir)
    results = {}
    if experiment.lower() == "e1":
        results["phases"] = plot_phase_regions(output_dir, overwrite=overwrite)
        for metric in ("hidden2", "false3", "oracle_risk2", "oracle_risk3_coord"):
            observed = next((key for key in (f"observed_{metric}", metric) if key in frame), None)
            theory = next((key for key in (f"theory_{metric}", f"{metric}_theory") if key in frame), None)
            if observed and theory:
                results[metric] = plot_theory_vs_observed(frame, output_dir / metric, observed=observed, theory=theory, overwrite=overwrite)
        metrics_path = Path(path).parent / "metrics.csv" if isinstance(path, (str, Path)) else None
        metrics_frame = _frame(metrics_path) if metrics_path is not None and metrics_path.exists() else frame
        if {"delta2", "delta3", "n", "method", "decision", "instance_id"}.issubset(metrics_frame.columns):
            grid = {}
            config_path = Path(path).parent / "config.json" if isinstance(path, (str, Path)) else None
            if config_path is not None and config_path.exists():
                planned = json.loads(config_path.read_text())
                grid = {"grid_delta2": planned.get("delta2"), "grid_delta3": planned.get("delta3")}
            results["empirical_phases"] = plot_empirical_phase_maps(metrics_frame, output_dir, **grid, overwrite=overwrite)
    elif experiment.lower() == "e3":
        x = next((key for key in ("sigma_u", "heterogeneity", "gamma") if key in frame), None)
        if x:
            for metric in ("f1_3", "ap_3", "brier_3", "recall_3"):
                if metric in frame:
                    results[metric] = plot_e3(frame, output_dir / metric, x=x, metric=metric, overwrite=overwrite)
    return results
