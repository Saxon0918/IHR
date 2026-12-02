# Revision Phase A/B: pre-execution scope

Baseline: main `bbf28e4f160963659771ebce36531c25ecca0f73`. User authorized actual revision development and experiments on 2026-12-02.
The exact protocol is preserved as revision_protocol.md; its n100 p_max typo is
corrected only in the audit: 160/257 = 0.622568093385214. Original E-series output
and Oracle No-go are not reclassified. No new project branch is requested.

## Declared scope

- R0: new formula/boundary/information-isolation tests, existing regression tests,
  independent full latent enumeration at n3/n4 and one n5 setting if memory permits.
- R0-07 computational smoke: n8/10/15, kappa2=2/kappa3=.5, five graphs per size;
  uniform/degree, fixed/unknown pi, paired exact EM and MCEM with the same actual
  starting parameter values and penalties. Unsolvable components remain skipped.
  This is not the full suggested 20-development/50-confirmation EM matrix.
- R2 smoke: five graphs in each of four uniform positive/null conditions (n50/100)
  and two n100 sigma1.5 degree conditions: 220 planned estimator calls.
- R2 uniform development: n50/100/300/1000, positive/null, twenty graphs per
  condition. Seven methods at n50/100 and five at n300/1000: 960 calls.
  Costly historical EM is explicitly outside the n>=300 parameter-only matrix.
- R1 development: n100, sigma0/1.5, twenty independent H per setting, thirteen
  single-factor conditions per H: 520 main posterior calls. Each H also has a
  separately recorded sparse fixed-reference joint-sample diagnostic for U_e.
  n300/1000, the full strength grid and interactions are outside this stage.
- Conditional R2 degree development: n100, positive sigma.5/1.5 and null
  sigma1.5, twenty graphs each, eight methods: 480 calls. Execute only after
  the uniform development diagnostic supports a usable shared-strength method.

No R3 confirmation, R4 performance study, R5 community/misspecification grid,
R6 new real holdout or R7 count-reconstruction study is started in this delivery.
The Expected-F1 implementation and count-information formula checks are small
mathematical references, not completed R4/R7 studies.

## Frozen choices before study data

Master seed 2026120209. Integer stage namespaces: smoke0, development1,
confirmation2, real_holdout3. Scenario/replicate/stream derive seeds through
SeedSequence, with separate config namespaces: R0=10, EM=11, R1=12, R2-smoke=20,
R2-uniform=21, R2-degree=22. Thus R1 and R2 do not accidentally reuse generated
networks. Each parameter/inference method gets a separate stream; all methods
within a scenario use the same H/G. Different scenarios are independently seeded.
Within R1 the same H/G and sampled error directions are retained for every level.

The finite-n generator uses kappa2/(n-1) in the uniform model and solves the
logistic intercept to match the exact conditional expected degree in the degree
model. pi=kappa3/C(n-1,2). Latent u are centered and never passed to ordinary fits.

The primary composite estimator uses omega1, lambda_u1 at the documented
L_T/(n-2) objective scale, kappa3 in [0,4], positive starting strengths .25/1/2
and a separate true zero model. These are fixed development settings, not a
claim of optimal tuning. Other shrinkage/weight grids have not been evaluated.
MOM legalization uses its analytic density-derived boundary, not an undisclosed
truth-dependent cap. Historical positive-floor MCEM remains a separate baseline;
fixed public kappa3=1 is not labeled fully unknown strength.

Main fixed inference remains 4 chains, 500 burn-in, 1000 retained sweeps, exact
components up to16, strict >.5 revision Hamming decision. R0 EM Monte Carlo
computational comparison uses its separately declared inner budget100/200.
R1 sparse reference samples are diagnostic only; they do not replace main scores.

Hardware probe showed 12 visible logical/6 physical CPUs, 16GiB system RAM and
about5.1GiB available at inspection; process-specific CPU limits were unknown.
At most two study processes, each native BLAS/OMP thread1. No accelerator assumed.
Method time limits and explicit failure states remain in every configuration.

## Evidence and stage judgments

R0 code/source hashes include recursive revision configurations and both
protocols. Current-source mathematical/regression validation gates study runs.
Saved per-method artifacts are hashed for resume and distinguish execution from
optimization/sampling quality. New revision results use a separate manifest.

Uniform Gate B is reported as development evidence only: for n300/1000 and
nonzero true kappa3, compare the signed mean relative bias to suggested .2 and
report RMSE, null absolute strength and explicit zero-model selection. Do not
infer robustness from cancellation in mean bias. No Gate C/D/E/F success is
declared from this development batch. Full confirmation criteria/conditions and
sample-size rules must be frozen in the next stage, before confirmation data.

All negative estimates, clipping, zero/degenerate outcomes, failures, timeouts,
quality warnings and skipped components remain. Per-candidate samples and
algorithm chains are not independent research networks; paired uncertainty
resamples graphs. Historical E2/E3 graphs and E5 windows are not confirmation.

Resource detection used the get-available-resources skill from Scientific Agent
Skills; only the planning summary is persisted, not a machine fingerprint.
Software acknowledgement is already in literature_novelty.md (Kassis et al.,
2026, arXiv:2609.00065); no new bibliographic verification is claimed here.
