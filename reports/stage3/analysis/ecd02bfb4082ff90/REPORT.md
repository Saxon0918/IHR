# Stage 3 D0/D1 analysis

This report contains development and mathematical diagnostics only. D2 confirmation, D3 structural performance and large D4/D5 studies have not been run by this analysis.

Verified 5 closed runs, 14,487 raw artifacts and 268,194,208 bytes before analysis.
Independent input accounting: 60 historical reused graphs; 210 new smoke/core/ODDS graphs; 1000 separate formula-validation Monte Carlo graphs. Method records, optimizer starts, quadrature refits and bootstrap draws are not additional networks.

Deterministic mathematical checks: exact_identities 6/6 passed; numerical_identities 28/28 passed; old_objective_identities 216/216 passed. Detailed case counts are in mathematical_checks.csv and the original hashed validation.json.

Expected complete bounded design: historical 60 reused; smoke 50 new; core 260 fitted-network inputs plus ODDS 180 statistics-only inputs; validation 1,000 low-cost formula-check graphs. Only completed runs listed in run_counts.csv contribute here; incomplete or absent later phases are not inferred complete.

`parameter_summary.csv` reports all planned method rows in each completed run, status/quality denominators and defined/finite/infinite/undefined metric counts. Nonreturned and inapplicable estimates are not replaced by zero. `quality_subset_parameter_summary.csv` is conditional sensitivity analysis and does not replace the full report.

`paired_b_mae_differences.csv` uses identical run/scenario/replicate/H/G pairs, with positive differences meaning MOM-RE3 is worse. All-returned and joint-no-warning subsets are separate. The 2,000-draw percentile bootstrap resamples whole graphs with fixed recorded seeds. These exploratory intervals do not establish equivalence or multiplicity-adjusted confirmation.

The null quantity n*b_hat/3 is the model-implied expected triad count, never an observed structural false-positive count. No structural predictions, AP, F1 or actual high-order FP were evaluated here. GEN-IID, historical/new GEN-CAL and GEN-ODDS are kept separate. CAL's fixed conditional mean-degree target is not exactly the IID population target.

Profiles are numerical best-found objective curves, not confidence intervals. Exact b=0 and tau=0 comparisons, weak-identification flags and quadrature warnings remain visible. RE3-LEGACYDOMAIN is a supplemental comparison with the historical positive probability floor; it is not pooled into the main MOM-RE3 results. A numerical Q64/128-to-Q128/256 escalation remains the same graph/method fit.

Analysis script SHA256: `57162ec90cda893a991ea060710825f9ce3e7d18549c3a9bd7a8ccd506ef5e04`. Exact archived source: `reports/stage3/analysis_sources/57162ec90cda893a991ea060710825f9ce3e7d18549c3a9bd7a8ccd506ef5e04.py`. Input run manifests and every exported artifact are recorded in analysis_audit.json.

Figures use explicit raw data, scoped Matplotlib styles and redundant markers; PNG/PDF/CSV/caption hashes are in figure_manifest.json. Publication-specific requirements are unspecified. Visual inspection remains a separate review step.

Visualization workflow acknowledgement: scientific-visualization skill, Scientific Agent Skills by K-Dense; Kassis et al. (2026), arXiv:2609.00065, https://doi.org/10.48550/arXiv.2609.00065. Bibliographic metadata is reused from the project acknowledgement, not newly independently verified.
