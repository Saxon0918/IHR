# IHR research log

## 2026-12-02 — implementation and initial verification

Protocol: docs/research_protocol.md, original v1.0 dated 2026-12-01.
Project destination: user-created IHR repository. Development and verification
are staged before installation, preserving the existing Git and PyCharm state.

The code implements independent Bernoulli 2/3 generation, exact mathematical
validation, fixed-parameter posterior inference, regularized empirical Bayes,
graph-only/Oracle separation, strict set metrics, and versioned E0--E6 runners.
Formal large-grid studies, unknown-community joint posterior sampling and full
Bayesian parameter integration are not claimed as completed experiments.

Initial independent modules passed their own tests. Cross-module review found
and repaired: noise metadata containing true projected edges; missing score-order
availability; resume without input-content validation; failure records omitted
from decision-group denominators; stale gates; and Oracle gate method seeds
overwriting one another. All have targeted regression tests.

Actual verification, experiment scope and decisions are appended below after
execution. Test fixtures are not research datasets or performance results.

### Executed E0

- Source snapshot commit: `072dfaa3e73e11240369d701f1c73530f6779eb0`.
- Source SHA256: `a7ce9c84cdb5b00a1f7a47b495b2812c95bc73bdf37fe55b6884431a6b40b746`.
- 120 tests passed; one third-party fontTools deprecation warning.
- 18 probability groups, 500 independent networks each, 9000 networks total;
  54 hidden/false/Oracle-risk metric rows. Maximum absolute standardized
  difference 3.8549139849; no 6-SE investigation flag. These are finite MC checks.
- E0 total wall time 41.74 seconds, including 14.35 seconds of pytest.
- Both appendix parameter groups reproduced to the declared exact tolerances.
- Wheel packaging and a separate target-directory installation/import/CLI smoke
  succeeded. No system interpreter packages were changed for IHR itself.

### Executed non-independent stress smoke

The separately declared `reports/e2_mismatch_actual.yaml` fixes n=100,
m2=100,m3=30,strength=.5, four S1--S4 generators and 10 networks each.
Public uniform rho=.02 and prior expected degree=1 were fixed before execution;
they are not fitted using test labels or interpreted as true parameters of the
fixed-count generator. All failures and MCMC quality warnings remain in raw logs.
See `reports/e2_mismatch_report.md` for the actual findings, including weaker
performance of the uniform posterior in high-overlap cases.

## 2026-12-02 — authorized exploratory continuation completed

The user explicitly requested that unfinished experiments continue. The old
Oracle gate remains `inconclusive_or_no_go`; authorization provenance is saved
in reports/continuation_authorization.json and in all seven run manifests.

Frozen code commit: `8ae9879cf3163971f28db1fd40fd4a5c33e3db88`; source SHA256:
`592d2c2113d19e59dc484bb7694dd4014aa274ac0c539a556bd388c392eb7615`.
E0 passed 153 tests, including accelerated/Python Gibbs equivalence, fresh final
sampling and resource/manifest regression checks. The 9,000 MC check networks
reuse the first-stage seeds and are not a new research replication sample.

All seven declared matrices have completed: node-background E3 (640 calls),
estimated S1--S4 E2 (200), noise (320), ablation (140), real data (144), bounded
efficiency (60), and the additional single-setting community E3 (160).
The 1,664 calls have 1,637 returned outputs, 18 unavailable graph-tool calls,
and nine preflight memory skips; 3,964 decision records remain. The quality
labels count 1,067 no-warning, 505 nonconverged and 65 sampling-warning calls,
with unavailable/skipped calls separately retained. Shared-fit copies are not
independent background fits. Exact saved counts are in the delivery audit.

The main E3 reuses the old 80 graphs, ablation reuses a 20-graph subset, and
four noise observations share each of 20 latent H. Real method seeds and
same-source windows are not independent data replications. These dependencies
are explicit in analysis pairing and prevent pooling every row as a sample.

The heterogeneous Oracle benefits were not stably retained by degree+block
estimation. Node-degree estimates improved some synthetic settings while
losing recall, and many fits did not meet the stopping rule. Learned pi reduced
negative-control false positives together with severe true-triple recall loss.
Real school/email windows did not show a stable estimated-background advantage.
These negative outcomes and all quality warnings were preserved without
retuning thresholds, priors or windows after observing scores.

Efficiency estimated-model runs reached n=1000; n=3000 exceeded the predeclared
1.5GiB working-set estimate budget and was skipped before allocation. Baselines
were actually run at n=3000. This is not an OOM observation or full protocol-grid
completion. Reports/continuation_report.md provides actual coverage and links
to raw data, descriptive real-data audits, paired analysis and figures.

## Revision development and experiments — 2026-12-02

Implemented revision Phase A/B and core R2 at frozen commit 97ad2ad / source
2b5ce0fd814d224f228aba08241c729b7aff6dc9212546187bfb7bbdff05b0a1.
All 284 tests passed, including the 153 historical tests. Seven runs completed:
R0, 60 matched EM comparisons, 220 R2 smoke records, 520 paired R1 records,
960 uniform and 480 degree R2 records, and an 80-combination same-graph MCEM
overlay. There are 2320 record units (2300 returned, 20 illegal-perturbation NA),
1955 with no quality warning; this is not 2320 independent graphs. The studies
generated 305 H; the overlay reuses R1's 40 H and runs a fresh matched posterior.

Uniform MOM-triangle recovered shared strength well at n300/1000; its interior
optimum equals uniform triad CL. Degree triad CL selected zero strength in all
40 positive graphs and had worse paired background and strength errors than
historical unknown-degree MCEM. This does not support proceeding to R3.
R1 distinguishes ranking from a fixed decision threshold; actual MCEM overlay
is a post-inspection development diagnostic with prior-matched public strength,
not causal attribution or independent confirmation. Sparse joint diagnostics
and many fits retain warnings. Infinite log errors are preserved.

See reports/revision/stage_report.md and analysis/REPORT.md for counts, CIs,
quality subsets, the partial R0 scope and bounded resource design. Seven
lossless archives preserve 8201 files with per-file hashes. Original E-series
results, indexes and inconclusive_or_no_go remain unchanged. R3--R7 were not
run. A separately versioned post-study public-prior dispatch fix must retain
the original study source and tests rather than relabeling old data.

Post-study API correction committed as 17381db. Released source
457ddcf143f611c0e5136c9a8478b96ac7b95941bf7c8b44939ae9ca8efe2586
passes 294 tests (10 additional regression cases). Eight actual technical fits
compare the frozen and release PE01/PE03 U/D dispatcher functions at public
kappa3=1 on an identical small graph and seed: rho, pi, parameters and initial
prior/shapes agree exactly. Timing fields are excluded. Original research
validation/gate/source bundle hashes remained unchanged. No performance
matrix was rerun or relabeled. See release_source_tests.json and
release_compatibility_manifest.json for the separate release evidence.

## Stage3 bounded D0/D1 evidence — 2026-12-02

Study code6b17e64847e2339970a83676478411a0862f6756 / source
081d63499bde0f951482325ef85315f8bde9172394eca719133a2fb67b5cdd6c remained
frozen through all seven runs. Full377 regressions passed without skips; six
analysis-contract tests passed separately. Pre-study review corrected profile
nuisance-success versus joint-stationarity labeling before any study began.

4445 records comprise1000 formula-MC statistics,240 historical fits+60 profiles,
465 smoke method rows,2500 core method rows and180 ODDS statistics. D1 uses490
new H (310 fitted-network inputs+180 statistics-only); historical60 and independent
formula-MC1000 are separate units. All outputs and quality/missing statuses are
preserved. Raw19011 files/610264308bytes are losslessly archived underresults/stage3.

MOM-RE3 improves weak heterogeneity but does not meet strong-positive .05
noninferiority or null requirements. IIDn100 weak/strong/null bMAE is
.247365/.412064/.202709; old unknown-degree MCEM is .719640/.301069/.000049.
CALn100 values are .255393/.434937/.297453 versus .569217/.291843/.004428.
Both positive MCEM quality intersections are empty, explicitly NA. Null harm
also remains in the joint-no-warning subsets. RE4 worsens strong/null outcomes.
Atn300 RE3 strongMAE falls to.221443; null meanb=.152884 still implies15.29 model
expected triples, not measured FP. Large-n MCEM and structural predictions were
not run in this matrix. No D2/D3 confirmation follows from these data.

Exact D0 controls and historical profiles reproduce the protocol. The new
calibration/tightness lemma is a restricted mathematical result, not finite-n
global identification, f2 LLN/CLT or originality. Full scope, warnings, paired
bootstrap intervals, generator differences and archive commands are in
reports/stage3/development_report.md. Previous E/R data and gates are unchanged.
