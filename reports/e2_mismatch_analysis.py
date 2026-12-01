"""Summarize the actually completed E2 mismatch smoke; no new inference."""
from pathlib import Path
from collections import Counter
import hashlib
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ihr.plotting import _style, _export


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/e2/4a142d19c522cf62/a7ce9c84cdb5"
OUT = ROOT / "reports"


def main():
    summary = json.loads((RUN / "summary.json").read_text())
    records = json.loads((RUN / "records.json").read_text())
    conditions = {r["condition_id"]: r["stress_kind"] for r in records}
    table = []
    for group in summary["groups"]:
        condition, method, decision = (group[key] for key in ("condition_id", "method", "decision"))
        subset = [r for r in records if r["condition_id"] == condition and r["method"] == method and r["decision"] == decision]
        warnings = {r["instance_id"] for r in subset if r.get("sampling_quality") == "engineering_warning"}
        row = {"stress_kind": conditions[condition], "condition_id": condition, "method": method,
               "decision": decision, "information_regime": group["information_regime"],
               "n_networks": group["n_networks"], "n_runs": group["n_runs"],
               "run_success_rate": group["run_success_rate"], "sampling_warning_networks": len(warnings),
               "scores_include_sampling_warnings": True,
               "source_run": str(RUN.relative_to(ROOT))}
        for key in ("f1_2", "f1_3", "ap_3", "recall_3", "precision_3", "brier_3", "nll_3", "normalized_risk_2", "normalized_risk_3", "exact"):
            metrics = group["metrics"].get(key, {})
            row[key] = metrics.get("mean")
            row[key + "_ci95_low"], row[key + "_ci95_high"] = metrics.get("ci95", [None, None])
        table.append(row)
    frame = pd.DataFrame(table).sort_values(["stress_kind", "method", "decision"])
    frame.to_csv(OUT / "e2_mismatch_summary.csv", index=False)

    structures = []
    for instance in sorted({r["instance_id"] for r in records}):
        subset = [r for r in records if r["instance_id"] == instance]
        item = subset[0]
        stats = json.loads((RUN / "instances" / instance / "structural_stats.json").read_text())
        structures.append({"instance_id": instance, "stress_kind": item["stress_kind"], "n": stats["n"],
            "projection_edges": stats["projection_edges"], "projection_density": stats["projection_density"],
            "true_2": stats["per_order"]["2"]["true_count"], "true_3": stats["per_order"]["3"]["true_count"],
            "candidate_3": stats["per_order"]["3"]["candidate_count"],
            "hidden_2_fraction": stats["per_order"]["2"]["hidden"]["value"],
            "hidden_3_fraction": stats["per_order"]["3"]["hidden"]["value"],
            "pair_overlap_fraction": stats["pair_overlap_fraction"]["value"],
            "max_candidate_component": item["max_component"],
            **stats["false_triangle_types"]})
    structural_frame = pd.DataFrame(structures)
    structural_frame.to_csv(OUT / "e2_mismatch_structural.csv", index=False)

    # All three posterior decision targets remain in the CSV. The predeclared
    # marginal_0.5 decision alone is displayed alongside each set/local method.
    plotted = frame[(frame.method != "public_uniform") | (frame.decision == "marginal_0.5")].copy()
    labels = {"pairwise": "Pairwise only", "triangles_residual": "Triangles+Residual",
              "public_uniform": "Uniform posterior (marginal; warnings retained)",
              "local_public": "Local score + residual", "klmdl": "KL-MDL defaults (output capped L=3)"}
    method_order = ["pairwise", "triangles_residual", "public_uniform", "local_public", "klmdl"]
    colors = ["#000000", "#0072B2", "#D55E00", "#009E73", "#CC79A7"]
    markers = ["x", "o", "s", "^", "D"]
    with _style():
        fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.3), layout="constrained")
        x = np.arange(4)
        for i, method in enumerate(method_order):
            points = plotted[plotted.method == method].set_index("stress_kind").reindex(["S1", "S2", "S3", "S4"])
            positions = x + (i - 2) * .12
            for ax, metric in zip(axes, ("f1_3", "recall_3")):
                ax.errorbar(positions, points[metric],
                            yerr=[points[metric] - points[metric + "_ci95_low"], points[metric + "_ci95_high"] - points[metric]],
                            color=colors[i], marker=markers[i], linestyle="none", capsize=2,
                            markersize=5, label=labels[method])
        for ax, ylabel in zip(axes, ("Exact-set F1 (size 3)", "Recall (size 3)")):
            ax.set(xticks=x, xticklabels=["S1\nlow overlap", "S2\nhigh overlap", "S3\nnested", "S4\nfalse cliques"],
                   ylabel=ylabel, ylim=(-.03, 1.04))
        axes[0].legend(fontsize=7, loc="center left", bbox_to_anchor=(.01, .43))
        axes[0].text(.02, .23, "Uniform posterior warnings retained: S2 2/10; S4 3/10",
                     transform=axes[0].transAxes, fontsize=8, color="#8A3B00")
        fig.suptitle("Actual non-independent stress smoke: n=100, 10 networks per condition", fontsize=11)
        caption = ("Actual E2 smoke, not S0-generated data: 10 independent fixed-count networks per S1–S4, each with "
                   "100 dyads and 30 triples. Points are mean F1/recall with 95% independent-network percentile bootstrap "
                   "CIs (2000 resamples, run seed 20261202). Public rho=0.02 and expected higher degree=1 were fixed before "
                   "evaluation. Uniform-posterior points use marginal_0.5 and retain all runs: S2 has 2/10 and S4 has 3/10 "
                   "sampling-quality warnings; completion does not establish reliable mixing. These warnings are also "
                   "present in the plotted source table. KL-MDL is the author default objective with outputs above L=3 "
                   "removed without splitting; its known triple suppression at sparse backgrounds is discussed in "
                   "docs/literature_crosscheck.md, so zero triple recall is not evidence of general inferiority. "
                   "Set/local and posterior decisions are distinct targets; no S0 risk formula is applied.")
        provenance = {"source_run": str(RUN.relative_to(ROOT)),
                      "source_records_sha256": hashlib.sha256((RUN / "records.json").read_bytes()).hexdigest(),
                      "source_summary_sha256": hashlib.sha256((RUN / "summary.json").read_bytes()).hexdigest(),
                      "source_code_sha256": "a7ce9c84cdb5b00a1f7a47b495b2812c95bc73bdf37fe55b6884431a6b40b746",
                      "bootstrap": 2000, "independent_networks_per_condition": 10,
                      "sampling_warning_networks": {"S1": 0, "S2": 2, "S3": 0, "S4": 3},
                      "warnings_retained": True}
        _export(fig, OUT / "e2_mismatch_f1_recall", plotted, caption, provenance, overwrite=True)

    print(frame[["stress_kind", "method", "decision", "f1_3", "recall_3", "sampling_warning_networks"]].to_string(index=False))
    print("STRUCTURAL_MEANS")
    print(structural_frame.groupby("stress_kind").mean(numeric_only=True).to_string())
    for method in ("klmdl", "public_uniform"):
        subset = [r for r in records if r["method"] == method and r["decision"] in {"set", "marginal_0.5"}]
        print(method, "predicted_triples", Counter(r["metrics"]["per_order"]["3"]["predicted_count"] for r in subset),
              "quality", Counter(str(r.get("sampling_quality")) for r in subset))


if __name__ == "__main__":
    main()
