# Stage 3 D0/D1 analysis

This report contains development and mathematical diagnostics only. D2 confirmation, D3 structural performance and large D4/D5 studies have not been run by this analysis.

Verified 7 closed runs, 18,997 raw artifacts and 608,051,455 bytes before analysis.
Independent input accounting: 60 historical reused graphs; 490 new smoke/core/ODDS graphs; 1000 separate formula-validation Monte Carlo graphs. Method records, optimizer starts, quadrature refits and bootstrap draws are not additional networks.

Deterministic mathematical checks: exact_identities 6/6 passed; numerical_identities 28/28 passed; old_objective_identities 216/216 passed. Detailed case counts are in mathematical_checks.csv and the original hashed validation.json.

Expected complete bounded design: historical 60 reused; smoke 50 new; core 260 fitted-network inputs plus ODDS 180 statistics-only inputs; validation 1,000 low-cost formula-check graphs. Only completed runs listed in run_counts.csv contribute here; incomplete or absent later phases are not inferred complete.

`parameter_summary.csv` reports all planned method rows in each completed run, status/quality denominators and defined/finite/infinite/undefined metric counts. Nonreturned and inapplicable estimates are not replaced by zero. `quality_subset_parameter_summary.csv` is conditional sensitivity analysis and does not replace the full report.

`paired_b_mae_differences.csv` uses identical run/scenario/replicate/H/G pairs, with positive differences meaning MOM-RE3 is worse. All-returned and joint-no-warning subsets are separate. The 2,000-draw percentile bootstrap resamples whole graphs with fixed recorded seeds. These exploratory intervals do not establish equivalence or multiplicity-adjusted confirmation.

The saved one-sided 95% bootstrap upper bound is compared with the protocol's suggested absolute .05 margin as a development screen. `noninferiority_confirmed` remains false because D2 confirmation has not occurred; null harm is assessed separately and cannot be offset by positive-condition benefits. An empty joint-no-warning subset has undefined differences and intervals.

The null quantity n*b_hat/3 is the model-implied expected triad count, never an observed structural false-positive count. No structural predictions, AP, F1 or actual high-order FP were evaluated here. GEN-IID, historical/new GEN-CAL and GEN-ODDS are kept separate. CAL's fixed conditional mean-degree target is not exactly the IID population target.

Profiles are numerical best-found objective curves, not confidence intervals. Exact b=0 and tau=0 comparisons, weak-identification flags and quadrature warnings remain visible. RE3-LEGACYDOMAIN is a supplemental comparison with the historical positive probability floor; it is not pooled into the main MOM-RE3 results. A numerical Q64/128-to-Q128/256 escalation remains the same graph/method fit.

Analysis script SHA256: `04e9382bda83f7ca44338a35a7d1434007d4a47621659d438a7240ae11102c17`. Exact archived source: `reports/stage3/analysis_sources/04e9382bda83f7ca44338a35a7d1434007d4a47621659d438a7240ae11102c17.py`. Input run manifests and every exported artifact are recorded in analysis_audit.json.

Figures use explicit raw data, scoped Matplotlib styles and redundant markers; PNG/PDF/CSV/caption hashes are in figure_manifest.json. Publication-specific requirements are unspecified. Visual inspection remains a separate review step.

Visualization workflow acknowledgement: scientific-visualization skill, Scientific Agent Skills by K-Dense; Kassis et al. (2026), arXiv:2609.00065, https://doi.org/10.48550/arXiv.2609.00065. Bibliographic metadata is reused from the project acknowledgement, not newly independently verified.
