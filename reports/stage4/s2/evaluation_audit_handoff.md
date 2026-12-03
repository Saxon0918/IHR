# Independent evaluation audit handoff

Working directory: `/private/tmp/ihr-stage4-s2-work`.

The frozen source is `06191bc53d66fcce2b90e73225bded773bae87d02393e0dd6ecaebdfd45f18f8`, implementation commit `c8a9f96033a3ecff5cdde81b87c4d96efd11e894`, version 0.7.1, with 760 passing technical tests. Do not modify `src`, `tests`, configs, preregistration, old freezes, or runtime raw files during formal execution. Independent audit scripts and new reports live in this report directory and do not enter the source fingerprint.

The first A, source `0dec63d70e04`, failed 2 of 249 comparisons. Both failures were the Q64 background logistic-slope integral at a9/v6.25/b4, for n100 and n300. Independent adaptive Gaussian integration identified insufficient Q64 convergence. The failed run remains closed and unchanged. `first_A_failure_analysis.json` binds its original manifest, summary, and artifact index hashes.

The corrected A run is `stage4_s2_runs/s2a_validation/1f819a1a65b3/06191bc53d66`. It passed 321/321 formal comparisons, including independent whole-Gaussian references for mu and all three derivatives. `corrected_A_independent_audit.json` also rechecks those references in eta coordinates and verifies the old failed artifacts are unchanged.

B is closed at `stage4_s2_runs/s2b_geometry/980f2f68d7be/06191bc53d66`. Independent audit passed: 312 point tasks, 888 raw candidate inversion checks, 54 near-collision rows, 24 fixed-background scans, and historical 12 x first20=240 rows. Both EXT3 and EXT5 satisfy the four-anchor Gate B. All 332 closed artifact hashes match. Across all 296 inversions per method, KKT failures remain RE3=54, EXT3=8, EXT5=54; legal outputs are 296 per method. This is no global solver or identification guarantee. Historical necessary-feasibility violations are 33/240, solely an exact-moment diagnostic. See `B_closed_independent_audit.json` (SHA256 `db9c56ba7c1742a866ba8455104e9d9cad2ffa44297c4baa303e4f5390f9b55b`).

C is running at `stage4_s2_runs/s2c_oracle/dc1e28426d86/06191bc53d66`, launched by root in session 13946. Log: `reports/stage4/s2/execution_logs/s2c.log`. CLI syntax is `PYTHONPATH=src /opt/anaconda3/bin/python -m ihr --root /private/tmp/ihr-stage4-s2-work stage4-s2 configs/stage4/s2c_oracle.yaml`; do not restart the active run. P1 plans 180 graphs, followed by resource-only admission of P2's remaining 180. There are 12 scenes, 30 original S1 EVAL graph prefixes per scene, 7 main methods, hence 360 graphs/2520 main rows. An automatic Gate C can pass only after full execution.

Known static ordering deviation: preregistration prose puts the four strong scenes before the two uniform-positive scenes in P1; frozen code sorts by `(n,tau,b,rep)` and therefore starts each n with uniform-positive. Root explicitly decided to preserve the frozen ordering and run, disclose the deviation, and require all 360 before judging Gate C. It is not an outcome-dependent selection. Root plans `execution_protocol_deviations.json`.

Use the independent scripts without importing the study controller:

```sh
PYTHONDONTWRITEBYTECODE=1 /opt/anaconda3/bin/python reports/stage4/s2/audit_geometry_outputs.py stage4_s2_runs/s2b_geometry/980f2f68d7be/06191bc53d66
PYTHONDONTWRITEBYTECODE=1 /opt/anaconda3/bin/python reports/stage4/s2/audit_oracle_outputs.py stage4_s2_runs/s2c_oracle/dc1e28426d86/06191bc53d66
```

The C script independently reconstructs G/H projection and all nine graph statistics; checks original EVAL prefixes and fingerprints; recomputes CAL first500 sample covariances, selected covariance scaling/inversion, and CAL/EVAL seed separation; checks main initialization membership in public grids/four starts/graph-derived EXT3 roots; and recomputes all defined three-part/six-square identities. At closure it additionally recomputes all risk denominators, shared paired bootstrap indices, both ends of missing-loss sensitivity intervals, and Gate C. Add `--output reports/stage4/s2/NEW_FILENAME.json` only for a new report outside runtime evidence.

The first 46 C graphs/322 rows passed the raw checks, with maximum delta identity error 4.20e-14 and six-square identity error 1.79e-13. This is a provisional numerical-integrity result, not a performance or quality conclusion. Review the final two strong-positive scenes' MAE/MSE, paired intervals, legal outputs, KKT/audit failure rates, wall overruns, and decomposition terms before deciding D. Root must write an evidence-bound expert admission; an automatic boolean Gate C alone is insufficient. No S2e, new holdout, or D execution is automatically authorized by these reports.

The n100 strong-positive scene has now closed all 30 graphs; see `C_n100_primary_complete_interim.json`. B1 MAE/MSE = .403430772/.289076767; EXT3 = .225688584/.076810200; EXT5-I = .249144968/.091024339; EXT5-ORACLE-W = .217620184/.070450377. The fixed paired-bootstrap Oracle MAE ratio is .539424 and difference interval [-.299057,-.074556]. However, Oracle KKT certification is only 7/30, with projected-gradient median 2.84e-5 and maximum .0023435; its Q128 numerical audit is complete for all30. B1/EXT3 KKT counts are29/30 and EXT5-I28/30. This is an actual weighted-solver quality concern, not an algebra/provenance failure. Keep C running unchanged and wait for the full n300 primary and all360 before deciding on D. The later 80-graph/560-row integrity snapshot is `C_first_primary_prefix_independent_audit.json`; independent weighted least-squares A checks agree within4.97e-14.
