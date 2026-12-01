"""Create figures only from the completed E3 run; never launch inference."""
from collections import Counter
import hashlib
import json
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ihr.candidates import enumerate_candidates
from ihr.evaluation import calibration, risk_coverage
from ihr.io import load_graph, load_truth, write_json
from ihr.plotting import plot_e3, plot_calibration, plot_risk_coverage, _frame, _style, _export


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/e3/bf3220a90ca518b6/a7ce9c84cdb5"
OUT = ROOT / "reports/e3_figures"
PRIMARY = {"oracle_uniform": "marginal_0.5", "oracle_heterogeneous": "marginal_0.5",
           "local_oracle": "local_threshold_residual", "triangles_residual": "set"}
LABELS = {"oracle_uniform": "Oracle mean background",
          "oracle_heterogeneous": "Oracle heterogeneous background",
          "local_oracle": "Local conditional score (Oracle rho)",
          "triangles_residual": "Triangles+Residual"}


def annotate(files, notes):
    """Add run/quality provenance to generated artifacts without changing data."""
    manifest_path = Path(files["manifest.json"])
    manifest = json.loads(manifest_path.read_text())
    manifest["source_run"] = str(RUN.relative_to(ROOT))
    manifest["source_records_sha256"] = hashlib.sha256((RUN / "records.json").read_bytes()).hexdigest()
    manifest["analysis_notes"] = notes
    text_path = Path(files["caption.txt"])
    text_path.write_text(text_path.read_text().rstrip() + " " + notes["caption_addendum"] + "\n")
    manifest["caption"] = text_path.read_text().strip()
    manifest["files"][".caption.txt"]["sha256"] = hashlib.sha256(text_path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


def title_primary(files, n, pure, metric, quality):
    """Keep computed means/CIs unchanged; show condition and warnings in-image."""
    data = pd.read_csv(files["csv"])
    data["n"] = n
    data["pure_dyad"] = pure
    warning_lookup = {(LABELS[q["method"]], q["sigma_u"]): q["sampling_warning_networks"] for q in quality}
    data["sampling_warning_networks"] = [warning_lookup.get((row.method, row.sigma_u), 0) for row in data.itertuples()]
    original = json.loads(Path(files["manifest.json"]).read_text())
    with _style():
        fig, ax = plt.subplots(figsize=(9.2, 5.2), layout="constrained")
        colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
        for i, (method, subset) in enumerate(data.groupby("method", sort=True)):
            subset = subset.sort_values("sigma_u")
            warnings = ",".join(str(int(v)) for v in subset.sampling_warning_networks)
            label = method + (f" (W={warnings})" if method.startswith("Oracle") else "")
            ax.errorbar(subset.sigma_u, subset["mean"],
                        yerr=[subset["mean"] - subset.ci95_low, subset.ci95_high - subset["mean"]],
                        color=colors[i % len(colors)], marker=["o", "s", "^", "D"][i % 4],
                        linestyle=["-", "--", ":", "-."][i % 4], capsize=3, label=label)
        ax.set(xlabel="Node heterogeneity sigma_u", ylabel=metric.replace("_", " "), xticks=[0, 1.5],
               title=f"n={n}; {'pure-dyad negative control' if pure else 'positive control'}; 10 networks per point")
        ax.set_ylim(0, None if metric == "fp_3" else 1)
        ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, .5))
        fig.suptitle("Actual E3: W gives retained sampling-warning counts at sigma=0,1.5", fontsize=9)
        return _export(fig, Path(files["png"]).with_suffix(""), data, original["caption"],
                       {**original["parameters"], "n": n, "pure_dyad": pure,
                        "warnings_are_shown_in_image": True}, overwrite=True)


def main():
    if not (RUN / "run_manifest.json").exists():
        raise RuntimeError("E3 has not completed; do not render partial results as final figures")
    OUT.mkdir(parents=True, exist_ok=True)
    records = json.loads((RUN / "records.json").read_text())
    manifest = json.loads((RUN / "run_manifest.json").read_text())
    flat = _frame(records)
    flat.to_csv(OUT / "all_run_records_flat.csv", index=False)
    rows = [r for r in records if r["method"] in PRIMARY and
            (r["decision"] == PRIMARY[r["method"]] or r["status"] != "ok")]
    frame = _frame(rows)
    frame["method_id"] = frame.method
    frame["method"] = frame.method.map(LABELS)
    frame.to_csv(OUT / "primary_records_with_failures.csv", index=False)
    outputs = []
    overview = []
    for n in (50, 100):
        for pure in (False, True):
            selected = frame[(frame.n == n) & (frame.pure_dyad == pure)].copy()
            quality = []
            for (method, sigma), subset in selected.groupby(["method_id", "sigma_u"]):
                unique = subset.drop_duplicates(["instance_id", "method_seed"])
                info = {"n": n, "pure_dyad": pure, "method": method, "sigma_u": float(sigma),
                        "recorded_networks": int(unique.instance_id.nunique()),
                        "completed_networks": int(unique[unique.status == "ok"].instance_id.nunique()),
                        "sampling_warning_networks": int(unique[unique.sampling_quality == "engineering_warning"].instance_id.nunique()),
                        "status_counts": dict(Counter(unique.status))}
                quality.append(info)
                overview.append(info)
            # Scores from failed executions remain NA; do not impute zero metrics.
            for metric in (["fp_3"] if pure else ["f1_3", "ap_3", "recall_3"]):
                plotted = selected if metric != "ap_3" else selected[selected.method_id != "triangles_residual"]
                files = plot_e3(plotted, OUT / f"n{n}__{'pure_dyad' if pure else 'positive'}__{metric}",
                                x="sigma_u", metric=metric, bootstrap=2000, seed=20261202, overwrite=True)
                files = title_primary(files, n, pure, metric, quality)
                notes = {"n": n, "pure_dyad": pure, "quality_by_method_sigma": quality,
                         "caption_addendum": "Only sigma_u=0 and 1.5 were run; connecting lines are visual guides, not an interpolated response model. "
                         "Means include all completed runs, including flagged sampling; counts and warnings by method/sigma are in this figure manifest "
                         "and primary_records_with_failures.csv. Failed/missing values remain NA. " +
                         ("This is the pure-dyad negative control; FP3 is an actual count. Positive-control recall is shown separately." if pure else
                          "Primary decisions are marginal_0.5 for both global Oracle methods and local_threshold_residual for local_oracle. "
                          "The deterministic baseline has no probability AP; its AP is NA in the source records.")}
                annotate(files, notes)
                outputs.append(files)
    write_json(OUT / "network_completion_and_quality.json", overview)

    # Descriptive pooled candidate calibration for one fixed condition. Pooling
    # is not candidate-level inference: no candidate bootstrap/CI is computed.
    calibration_summary = []
    selected_rows = [r for r in records if r.get("n") == 100 and r.get("sigma_u") == 1.5
                     and r.get("pure_dyad") is False and r.get("method") in {"oracle_uniform", "oracle_heterogeneous"}
                     and (r.get("decision") == "marginal_0.5" or r.get("status") != "ok")]
    for method in ("oracle_uniform", "oracle_heterogeneous"):
        method_rows = [r for r in selected_rows if r["method"] == method]
        identities = {(r["instance_id"], r["method_seed"]): r for r in method_rows}
        for universe in ("full", "feasible"):
            labels, probabilities, explicit_rows, network_rows = [], [], [], []
            implicit = 0
            sources = []
            for record in identities.values():
                identity = record["instance_id"]
                case = RUN / "instances" / identity
                base = {"instance_id": identity, "method": method, "method_seed": record["method_seed"],
                        "status": record["status"], "sampling_quality": record.get("sampling_quality"),
                        "quality_status": record.get("quality_status"), "universe": universe}
                if record["status"] != "ok":
                    network_rows.append({**base, "included": False, "exclusion": "execution_not_completed"})
                    continue
                score_path = case / method / str(record["method_seed"]) / "posterior_scores.jsonl"
                if not score_path.exists():
                    network_rows.append({**base, "included": False, "exclusion": "missing_score_file"})
                    continue
                graph, truth = load_graph(case / "graph.json"), load_truth(case / "truth.json")
                actual = {e for e in truth.edges if len(e) == 3}
                lines = [json.loads(line) for line in score_path.read_text().splitlines()]
                default = float(lines[0]["default_score"])
                if default != 0:
                    raise ValueError("This aggregation declares default zero; encountered a different saved default")
                scores = {tuple(item["edge"]): float(item["probability"]) for item in lines[1:] if len(item["edge"]) == 3}
                if universe == "feasible":
                    candidates = enumerate_candidates(graph, 3, max_candidates=100000)
                    if candidates.truncated:
                        raise ValueError("Cannot silently truncate the common feasible calibration universe")
                    allowed = set(candidates.candidates)
                    scores = {e: p for e, p in scores.items() if e in allowed}
                    positive = actual & allowed
                    size = len(allowed)
                else:
                    positive = actual
                    size = comb(graph.n, 3)
                explicit = set(scores) | positive
                # A real edge omitted from the scoring dictionary remains a
                # positive with default probability zero, never a deleted FN.
                network_implicit = size - len(explicit)
                if network_implicit < 0:
                    raise ValueError("Explicit calibration candidates exceed the declared universe")
                implicit += network_implicit
                for edge in sorted(explicit):
                    y, p = int(edge in positive), scores.get(edge, default)
                    labels.append(y)
                    probabilities.append(p)
                    explicit_rows.append({"instance_id": identity, "edge": ",".join(map(str, edge)), "label": y,
                                          "probability": p, "explicitly_scored": edge in scores})
                network_rows.append({**base, "included": True, "exclusion": None,
                    "universe_size": size, "positive_count": len(positive), "explicit_count": len(explicit),
                    "implicit_negative_count": network_implicit, "unscored_positive_count": len(positive - set(scores)),
                    "truth_positive_count_full": len(actual), "candidate_recall_numerator": len(actual & set(scores)),
                    "candidate_recall_denominator": len(actual)})
                for source in (case / "graph.json", case / "truth.json", score_path):
                    sources.append({"path": str(source.relative_to(ROOT)), "sha256": hashlib.sha256(source.read_bytes()).hexdigest()})
            network_frame = pd.DataFrame(network_rows)
            included = network_frame[network_frame.included]
            n_networks = int(included.instance_id.nunique()) if len(included) else 0
            warning_networks = int(included[included.sampling_quality == "engineering_warning"].instance_id.nunique()) if len(included) else 0
            stem = f"n100_sigma1p5_positive__{method}__{universe}"
            pd.DataFrame(explicit_rows).to_csv(OUT / (stem + "__explicit_scores.csv"), index=False)
            network_frame.to_csv(OUT / (stem + "__network_counts.csv"), index=False)
            if not n_networks:
                calibration_summary.append({"method": method, "universe": universe, "included_networks": 0,
                                            "status": "no_completed_scores"})
                continue
            reliability = calibration(labels, probabilities, implicit_negatives=implicit, bins=10)
            selective = risk_coverage(labels, probabilities, implicit_negatives=implicit)
            write_json(OUT / (stem + "__calibration.json"), reliability)
            write_json(OUT / (stem + "__risk_coverage.json"), selective)
            short_label = "Mean Oracle" if method == "oracle_uniform" else "Heterogeneous Oracle"
            label = f"{short_label}; {universe}; N={n_networks}; W={warning_networks}"
            notes = {"condition": {"n": 100, "sigma_u": 1.5, "pure_dyad": False},
                     "method": method, "universe": universe, "planned_networks": 10,
                     "included_networks": n_networks, "sampling_warning_networks": warning_networks,
                     "implicit_negatives": implicit, "sources": sources,
                     "caption_addendum": f"Fixed actual n=100, sigma_u=1.5 positive condition; {n_networks}/10 networks included, "
                     f"{warning_networks} included networks have sampling warnings. Warnings are retained; skipped executions are listed in the network-count CSV. "
                     "Candidate counts are pooled descriptively across networks; no candidate bootstrap or candidate-independence CI is used. "
                     "Implicit full-universe negatives are counted combinatorially and unscored real positives retain probability zero. "
                     "Full-universe ease must be interpreted alongside the feasible-candidate figure and positive precision/recall curve."}
            for kind, result, plotter in (("reliability", reliability, plot_calibration), ("risk_coverage", selective, plot_risk_coverage)):
                files = plotter(result, OUT / (stem + "__" + kind), label=label, overwrite=True)
                annotate(files, notes)
                outputs.append(files)
            calibration_summary.append({"method": method, "universe": universe, "included_networks": n_networks,
                "sampling_warning_networks": warning_networks, "explicit_candidates": len(labels),
                "implicit_negatives": implicit, "total_candidates": len(labels) + implicit,
                "positives": int(sum(labels)), "ece": reliability["ece"], "no_candidate_bootstrap": True})
    write_json(OUT / "calibration_population_summary.json", calibration_summary)
    write_json(OUT / "figure_index.json", {"source_run_manifest": manifest,
                                           "figures": outputs, "calibration_populations": calibration_summary})
    print(json.dumps({"figures": len(outputs), "calibration_populations": calibration_summary}, indent=2))


if __name__ == "__main__":
    main()
