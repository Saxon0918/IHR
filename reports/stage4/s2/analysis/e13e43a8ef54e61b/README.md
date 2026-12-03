# S2 source-grounded analysis

Status: reviewed_final.

Selected frozen study source: `06191bc53d66fcce2b90e73225bded773bae87d02393e0dd6ecaebdfd45f18f8`.

The formal failed A attempts remain in validation history. Geometry, historical Oracle reuse, DEV and unexecuted EVAL2 are distinct scopes.

No simulation, estimator fitting, weight selection or bootstrap is performed here. Sensitivity ranges are not confidence intervals.

## Actual stage availability

- s2a_validation: completed (deterministic validation).
- s2b_geometry: completed (deterministic geometry / historical S1 diagnostic).
- s2c_oracle: completed (historical S1 EVAL reuse / Oracle mechanism).
- s2d_development: excluded_by_explicit_analysis_scope (DEV exploratory graph-only development).
- s2e_holdout: not_rendered_without_separate_EVAL2_analysis_authorization (EVAL2 independent internal validation, only if separately authorized).

## Exported figures

- [F8_validation_history](F8_validation_history.png), [PDF](F8_validation_history.pdf), [data](F8_validation_history.csv), [caption](F8_validation_history.caption.md).
- [F1_parameter_moment_map_n100](F1_parameter_moment_map_n100.png), [PDF](F1_parameter_moment_map_n100.pdf), [data](F1_parameter_moment_map_n100.csv), [caption](F1_parameter_moment_map_n100.caption.md).
- [F1_parameter_moment_map_n300](F1_parameter_moment_map_n300.png), [PDF](F1_parameter_moment_map_n300.pdf), [data](F1_parameter_moment_map_n300.csv), [caption](F1_parameter_moment_map_n300.caption.md).
- [F1_spectrum_n100](F1_spectrum_n100.png), [PDF](F1_spectrum_n100.pdf), [data](F1_spectrum_n100.csv), [caption](F1_spectrum_n100.caption.md).
- [F1_spectrum_n300](F1_spectrum_n300.png), [PDF](F1_spectrum_n300.pdf), [data](F1_spectrum_n300.csv), [caption](F1_spectrum_n300.caption.md).
- [F2_population_inversion](F2_population_inversion.png), [PDF](F2_population_inversion.pdf), [data](F2_population_inversion.csv), [caption](F2_population_inversion.caption.md).
- [F2_inversion_statuses](F2_inversion_statuses.png), [PDF](F2_inversion_statuses.pdf), [data](F2_inversion_statuses.csv), [caption](F2_inversion_statuses.caption.md).
- [F1_near_collisions](F1_near_collisions.png), [PDF](F1_near_collisions.pdf), [data](F1_near_collisions.csv), [caption](F1_near_collisions.caption.md).
- [F2_population_parameter_boundary](F2_population_parameter_boundary.png), [PDF](F2_population_parameter_boundary.pdf), [data](F2_population_parameter_boundary.csv), [caption](F2_population_parameter_boundary.caption.md).
- [F2_historical_feasibility](F2_historical_feasibility.png), [PDF](F2_historical_feasibility.pdf), [data](F2_historical_feasibility.csv), [caption](F2_historical_feasibility.caption.md).
- [F1_profile_n100_tau0p0](F1_profile_n100_tau0p0.png), [PDF](F1_profile_n100_tau0p0.pdf), [data](F1_profile_n100_tau0p0.csv), [caption](F1_profile_n100_tau0p0.caption.md).
- [F1_profile_n100_tau0p5](F1_profile_n100_tau0p5.png), [PDF](F1_profile_n100_tau0p5.pdf), [data](F1_profile_n100_tau0p5.csv), [caption](F1_profile_n100_tau0p5.caption.md).
- [F1_profile_n100_tau1p5](F1_profile_n100_tau1p5.png), [PDF](F1_profile_n100_tau1p5.pdf), [data](F1_profile_n100_tau1p5.csv), [caption](F1_profile_n100_tau1p5.caption.md).
- [F1_profile_n300_tau0p0](F1_profile_n300_tau0p0.png), [PDF](F1_profile_n300_tau0p0.pdf), [data](F1_profile_n300_tau0p0.csv), [caption](F1_profile_n300_tau0p0.caption.md).
- [F1_profile_n300_tau0p5](F1_profile_n300_tau0p5.png), [PDF](F1_profile_n300_tau0p5.pdf), [data](F1_profile_n300_tau0p5.csv), [caption](F1_profile_n300_tau0p5.caption.md).
- [F1_profile_n300_tau1p5](F1_profile_n300_tau1p5.png), [PDF](F1_profile_n300_tau1p5.pdf), [data](F1_profile_n300_tau1p5.csv), [caption](F1_profile_n300_tau1p5.caption.md).
- [F1_fixed_background_C10](F1_fixed_background_C10.png), [PDF](F1_fixed_background_C10.pdf), [data](F1_fixed_background_C10.csv), [caption](F1_fixed_background_C10.caption.md).
- [F5_s2c_oracle_absolute_risk_n100](F5_s2c_oracle_absolute_risk_n100.png), [PDF](F5_s2c_oracle_absolute_risk_n100.pdf), [data](F5_s2c_oracle_absolute_risk_n100.csv), [caption](F5_s2c_oracle_absolute_risk_n100.caption.md).
- [F5_s2c_oracle_absolute_risk_n300](F5_s2c_oracle_absolute_risk_n300.png), [PDF](F5_s2c_oracle_absolute_risk_n300.pdf), [data](F5_s2c_oracle_absolute_risk_n300.csv), [caption](F5_s2c_oracle_absolute_risk_n300.caption.md).
- [F5_s2c_oracle_coverage_fallback](F5_s2c_oracle_coverage_fallback.png), [PDF](F5_s2c_oracle_coverage_fallback.pdf), [data](F5_s2c_oracle_coverage_fallback.csv), [caption](F5_s2c_oracle_coverage_fallback.caption.md).
- [F5_s2c_oracle_saved_fit_statuses](F5_s2c_oracle_saved_fit_statuses.png), [PDF](F5_s2c_oracle_saved_fit_statuses.pdf), [data](F5_s2c_oracle_saved_fit_statuses.csv), [caption](F5_s2c_oracle_saved_fit_statuses.caption.md).
- [F5_s2c_oracle_S2_ORACLE_W_paired_MAE](F5_s2c_oracle_S2_ORACLE_W_paired_MAE.png), [PDF](F5_s2c_oracle_S2_ORACLE_W_paired_MAE.pdf), [data](F5_s2c_oracle_S2_ORACLE_W_paired_MAE.csv), [caption](F5_s2c_oracle_S2_ORACLE_W_paired_MAE.caption.md).
- [F6_s2c_oracle_b_ECDF_n100](F6_s2c_oracle_b_ECDF_n100.png), [PDF](F6_s2c_oracle_b_ECDF_n100.pdf), [data](F6_s2c_oracle_b_ECDF_n100.csv), [caption](F6_s2c_oracle_b_ECDF_n100.caption.md).
- [F6_s2c_oracle_b_ECDF_n300](F6_s2c_oracle_b_ECDF_n300.png), [PDF](F6_s2c_oracle_b_ECDF_n300.pdf), [data](F6_s2c_oracle_b_ECDF_n300.csv), [caption](F6_s2c_oracle_b_ECDF_n300.caption.md).
- [F6_s2c_oracle_zero_rates_bias](F6_s2c_oracle_zero_rates_bias.png), [PDF](F6_s2c_oracle_zero_rates_bias.pdf), [data](F6_s2c_oracle_zero_rates_bias.csv), [caption](F6_s2c_oracle_zero_rates_bias.caption.md).
- [F7_s2c_oracle_background_errors](F7_s2c_oracle_background_errors.png), [PDF](F7_s2c_oracle_background_errors.pdf), [data](F7_s2c_oracle_background_errors.csv), [caption](F7_s2c_oracle_background_errors.caption.md).
- [F7_s2c_oracle_residuals_sensitivity](F7_s2c_oracle_residuals_sensitivity.png), [PDF](F7_s2c_oracle_residuals_sensitivity.pdf), [data](F7_s2c_oracle_residuals_sensitivity.csv), [caption](F7_s2c_oracle_residuals_sensitivity.caption.md).
- [F3_historical_Oracle_risk_n100](F3_historical_Oracle_risk_n100.png), [PDF](F3_historical_Oracle_risk_n100.pdf), [data](F3_historical_Oracle_risk_n100.csv), [caption](F3_historical_Oracle_risk_n100.caption.md).
- [F3_historical_Oracle_signed_terms_n100](F3_historical_Oracle_signed_terms_n100.png), [PDF](F3_historical_Oracle_signed_terms_n100.pdf), [data](F3_historical_Oracle_signed_terms_n100.csv), [caption](F3_historical_Oracle_signed_terms_n100.caption.md).
- [F3_historical_Oracle_risk_n300](F3_historical_Oracle_risk_n300.png), [PDF](F3_historical_Oracle_risk_n300.pdf), [data](F3_historical_Oracle_risk_n300.csv), [caption](F3_historical_Oracle_risk_n300.caption.md).
- [F3_historical_Oracle_signed_terms_n300](F3_historical_Oracle_signed_terms_n300.png), [PDF](F3_historical_Oracle_signed_terms_n300.pdf), [data](F3_historical_Oracle_signed_terms_n300.csv), [caption](F3_historical_Oracle_signed_terms_n300.caption.md).
- [F8_s2c_oracle_fit_resources](F8_s2c_oracle_fit_resources.png), [PDF](F8_s2c_oracle_fit_resources.pdf), [data](F8_s2c_oracle_fit_resources.csv), [caption](F8_s2c_oracle_fit_resources.caption.md).
- [F8_s2c_oracle_candidate_quadrature](F8_s2c_oracle_candidate_quadrature.png), [PDF](F8_s2c_oracle_candidate_quadrature.pdf), [data](F8_s2c_oracle_candidate_quadrature.csv), [caption](F8_s2c_oracle_candidate_quadrature.caption.md).
- [F8_geometry_resources](F8_geometry_resources.png), [PDF](F8_geometry_resources.pdf), [data](F8_geometry_resources.csv), [caption](F8_geometry_resources.caption.md).

All exported figures were visually reviewed; observations and complete figure IDs are bound in visual_review.json.

Plotting guidance: the local Matplotlib skill; provenance/hash and Scientific Agent Skills DOI are recorded in the manifest.
