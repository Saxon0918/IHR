# Stage 4 first execution contract

Date: 2026-12-03 (Asia/Shanghai). Baseline: b660f8b49f977c41803c9dbd652ab5fda9b0b490, IHR 0.4.0.

The verbatim protocol is `docs/stage4_protocol.md`. Its section 32 authorizes **S0 only** in this first execution. No S1 calibration graphs, GMM fits, S3 detection matrix, S5 reconstruction or S6 confirmation are included. Historical Stage 1–3 evidence is immutable.

Independent unit: one whole generated hypergraph and its projection. Candidates, moments, branches, bootstrap draws, optimizations and Oracle interventions are not new independent graphs. Truth is accessible only to validation/evaluation; graph statistics accept Graph and public integer m. Population APIs take explicit parameters and are not graph-only estimators.

S0-A: independent finite U/D/Z enumeration, all graph lookup statistics calculated by explicit marked subsets, n3/n4 endpoints and nonuniform effect laws, and the protocol n5 case (33,554,432 states streamed, <=256 MiB estimated reference arrays). Check probability tolerance 1e-10; gradients mixed scale tolerance 1e-6; GH Q16/32/64/128 and Q64–128 changes divided by fixed moment scales <=1e-4. q=0 polynomial endpoints, zero support and rank deficiency are explicit.

S0-B: complete labelled degree pools for all n3/n4/n5 graphs and the n6 all-degree-two pool; every proposal counts, including lazy/invalid. Enumerate kernel, stationarity, powers and exact rank level at fixed small B/L; tiny branch configurations independently cross-check the binomial sum. At B=9, alpha=.25 compare exact-test and parallel-test rejection probability under the fixed finite-pool artificial tilt P(G) proportional to exp(T(G)), for L=0/1/2/5. This is a technical exact probability reference, not GEN-IID alternative performance. No large conditional power study.

S0-C: exactly the 260 Stage3 D1-core graphs (200 IID, 60 CAL), 20 graphs per condition; no smoke, ODDS or older reused graphs. Verify Stage3 indexed input SHA256 and semantic graph/truth hashes, reproject truth, reproduce all old moments. Read and hash the final historical data_units, numerical_quality, parameter_summary and paired_b_mae_differences tables. New A fractions .1/.3 of n-1 and C fractions .05/.1/.2 of n-3 use integer half-up rounding, bounded to legal range. C0 is an explicit reference. Report every m, not a selected best result.

Preliminary information: Oracle IID parameters, alpha/tau/b coordinates (tau0 uses one-sided v=tau²); fixed row scales (7,70,5,1000,1,1,5,5,5). Entire joint sample covariance from the same 20 graphs, unregularized primary information; 200 paired whole-graph bootstrap draws, master seed 2026120304. Sets RE3, RE4, ABS3, EXT3-C10, EXT5-C05/C10/C20 are descriptive diagnostics, not fitted methods. No shrinkage is used to rescue primary information. CAL has descriptive covariance/retention only: the finite IID population/Jacobian is not exact for CAL. Bootstrap/information reuse historical graphs and provide no independent risk confirmation. Boundary linear information is a directional diagnostic, not a boundary risk theorem.

Exact moment sets follow protocol section 13: RE3=(mu,f2,t), RE4=(mu,f2,t,f3), ABS3=(mu,A10,t), EXT3-C10=(mu,A10,C10), EXT5-Cx=(mu,A10,A30,t,Cx), x=.05/.10/.20. These names are information diagnostics only, not developed/fitted estimators. Their nine-vector row indices are recorded in every group output.

Source/config/tests/contracts/preregistration are committed before the research run. Source file hashes, environment, config and raw outputs are indexed. Failures are preserved. Technical preflight executions are labelled as such and do not become research replicates. S0 failure stops expansion; S0 pass is not automatic authorization for S1.
